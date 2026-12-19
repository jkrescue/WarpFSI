# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prescribed tandem hydrofoils on a fixed MAC grid."""

import argparse
from pathlib import Path

import numpy as np

import warp as wp
import warp.ibm

N = 448
CHORD = 60
SPEED = 0.1
PERIOD = 1440
RE = 200
FRAMES = 72


def foil():
    """Closed NACA 0018 contour sampled uniformly in arc length."""
    theta = np.linspace(0, 2 * np.pi, 2049)
    x = (1 - np.cos(theta)) / 2
    y = 0.9 * np.sign(np.sin(theta)) * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))] * CHORD
    s = np.linspace(0, arc[-1], round(arc[-1] / 1.25), endpoint=False)
    return CHORD * np.column_stack([np.interp(s, arc, v) for v in (x - 0.25, y)])


def motion(t, index, lag=np.pi / 2):
    frequency = 2 * np.pi / PERIOD
    phase = frequency * t - index * lag
    amplitude = 0.48 * CHORD
    pitch = np.deg2rad(38)
    pose = [
        CHORD * (1.1 + 2.5 * index),
        N / 2 + amplitude * np.sin(phase),
        -pitch * np.cos(phase),
    ]
    twist = [
        0,
        frequency * amplitude * np.cos(phase),
        frequency * pitch * np.sin(phase),
    ]
    return np.array([pose, twist])


def simulate(folder, device, cycles=8, *, verbose=True, bodies=2, lag=np.pi / 2):
    """Advance with unit time steps and save the last period only."""
    if bodies not in (1, 2) or cycles < 1 or not np.isfinite(lag):
        raise ValueError("Use one or two foils, positive cycles and finite phase lag")
    if verbose:
        print("step rms_slip/U interior_max_div max_component")
    with wp.ScopedDevice(device):
        project = wp.ibm.PressureProjector(N, inlet=True, backend="fft")
        grid = wp.ibm.make_grid_2d()
        local = wp.array(foil(), dtype=wp.float64)
        m = len(local)
        state = wp.empty(2, dtype=wp.vec3d)
        points = wp.empty((bodies * m, 2), dtype=wp.float64)
        target, sampled, impulse = (wp.empty_like(points) for _ in range(3))
        gain = wp.array([1.25], dtype=wp.float64)
        valid = wp.empty(points.shape, dtype=wp.int32)
        initial = np.zeros((2, N, N))
        initial[0] = SPEED
        u = wp.array(initial, dtype=wp.float64)
        tmp, delta = wp.empty_like(u), wp.empty_like(u)
        rhs = wp.empty((N, N), dtype=wp.float64)
        phi = wp.empty_like(rhs)

        def gather():
            wp.launch(wp.ibm.gather_mac2d, points.shape, [u, points, grid], [sampled])

        for step in range(1, cycles * PERIOD + 1):
            for i in range(bodies):
                state.assign(motion(step, i, lag))
                section = slice(i * m, (i + 1) * m)
                wp.launch(
                    wp.ibm.transform_rigid_markers,
                    m,
                    [local, state[:1], state[1:]],
                    [points[section], target[section]],
                )
            wp.launch(wp.ibm.predict_velocity, u.shape, [u, SPEED * CHORD / RE, 1.0, 1, 0], [tmp])
            project(tmp, u, rhs=rhs, phi=phi)
            record = step % (PERIOD // FRAMES) == 0
            if record:
                reaction = np.zeros((bodies, 2))
            for _ in range(4):
                gather()
                wp.launch(wp.ibm.compute_direct_forcing, points.shape, [sampled, target, gain], [impulse])
                if record:
                    reaction -= impulse.numpy().reshape(bodies, m, 2).sum(axis=1)
                delta.zero_()
                wp.launch(
                    wp.ibm.scatter_add_mac2d,
                    points.shape,
                    [points, impulse, grid],
                    [delta, valid],
                )
                project(delta, tmp, rhs=rhs, phi=phi)
                wp.launch(wp.ibm.add_velocity_increment, u.shape, [u, tmp], [delta])
                u, delta = delta, u
            if record:
                gather()
                field = u.numpy()
                slip = np.sqrt(np.mean(np.sum((sampled.numpy() - target.numpy()) ** 2, axis=1))) / SPEED
                div = np.diff(field[0], axis=0) + np.diff(field[1, :-1], axis=1, append=field[1, :-1, :1])
                residual = np.abs(div).max()
                if verbose:
                    print(step, slip, residual, np.max(abs(field)), flush=True)
                if not valid.numpy().all() or not residual < 1e-10 or not np.isfinite(slip):
                    raise ArithmeticError(f"Invalid solution at step {step}")
                if step > (cycles - 1) * PERIOD:
                    np.savez(
                        folder / f"{step:05}.npz",
                        u=field,
                        points=points.numpy(),
                        step=step,
                        reaction=reaction,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.folder.mkdir(parents=True)
    simulate(args.folder, args.device)
