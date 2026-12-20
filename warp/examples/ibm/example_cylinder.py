# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cylinder wake at Re=100 with a fixed or transversely supported body."""

import argparse

import numpy as np

import warp as wp
import warp.ibm

SPEED = 0.1
RE = 100.0


def peak_frequency(time, signal):
    """Estimate cycles per unit time from consecutive rising mean crossings."""
    time, signal = np.asarray(time), np.asarray(signal)
    if (
        time.ndim != 1
        or signal.shape != time.shape
        or time.size < 2
        or not np.isfinite(time).all()
        or not np.isfinite(signal).all()
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Provide finite signals with increasing times")
    centered = signal - np.mean(signal)
    i = np.flatnonzero((centered[:-1] <= 0) & (centered[1:] > 0))
    if len(i) < 4 or np.ptp(signal) < 1e-8:
        raise ValueError("Need at least three resolved periods")
    crossings = time[i] - centered[i] * np.diff(time)[i] / np.diff(centered)[i]
    return 1 / np.mean(np.diff(crossings))


def momentum_force(before, after, pressure, viscosity, dt, left, right):
    """Fluid reaction from the conservative MAC momentum budget across an x strip.

    The strip [left, right) must enclose all spread impulses and exclude the
    inlet and outlet. Periodic y fluxes cancel. Pressure is the sum of all
    projection potentials on the step divided by dt.
    """
    if not 0 < left < right < before.shape[1] - 1:
        raise ValueError("Momentum strip must be inside the domain")
    u, v = before

    def flux(i):
        # Positive x fluxes at the west faces of the two momentum cells.
        xx = (0.5 * (u[i - 1] + u[i])) ** 2 + pressure[i - 1]
        xy = 0.25 * (v[i - 1] + v[i]) * (u[i] + np.roll(u[i], 1))
        diffusion = viscosity * (before[:, i] - before[:, i - 1])
        return (np.stack((xx, xy)) - diffusion).sum(axis=1)

    storage = (after[:, left:right] - before[:, left:right]).sum(axis=(1, 2)) / dt
    return flux(left) - flux(right) - storage


def simulate(
    device="cuda:0",
    *,
    diameter=16,
    dt=1.0,
    duration=120,
    reduced_velocity=None,
    domain=16,
    cubic=False,
    corrections=4,
    relaxation=None,
    on_sample=None,
):
    """Compute a fixed or transversely supported cylinder wake.

    Optional on_sample(row, u) receives each diagnostic row and a borrowed MAC array.
    Copy any required data before the callback returns.

    Return history rows (tU/D, drag coefficient, lift coefficient, y/D,
    probe v/U, RMS slip/U), final MAC velocities, reference markers and
    final pressure. For a moving cylinder drag is NaN and pressure is None.
    The square has side length domain times diameter. The center is one
    quarter of the way downstream. Use cubic=True for matched cubic transfer.
    For transverse motion the dry mass ratio is 10. Subtract the displaced
    mass in the support update and restore its acceleration term in lift.
    This assumes no penetration and incompressibility. Both branches check
    the final grid reaction against an independent momentum strip.
    Optional relaxation factors scale the base gain once per correction.
    Their stability depends on geometry, forcing and marker spacing.
    """
    if (
        type(diameter) is not int
        or diameter < 8
        or not np.isfinite([dt, duration]).all()
        or dt <= 0
        or duration <= 0
        or (reduced_velocity is not None and (not np.isfinite(reduced_velocity) or reduced_velocity <= 0))
    ):
        raise ValueError("Expected D >= 8 and positive time scales and reduced velocity")
    if type(domain) is not int or domain < 12 or type(corrections) is not int or corrections < 1:
        raise ValueError("Expected a domain of at least 12 diameters and positive correction count")
    if relaxation is not None:
        relaxation = np.asarray(relaxation, dtype=np.float64)
        if relaxation.shape != (corrections,) or not np.isfinite(relaxation).all() or np.any(relaxation <= 0):
            raise ValueError("Expected one positive finite factor per correction")
    n = domain * diameter
    gather = wp.ibm.gather_mac2d_cubic if cubic else wp.ibm.gather_mac2d
    scatter = wp.ibm.scatter_add_mac2d_cubic if cubic else wp.ibm.scatter_add_mac2d
    center = np.array([n // 4, n / 2])
    count = round(np.pi * diameter)
    angle = np.arange(count) * (2 * np.pi / count)
    surface = center + diameter / 2 * np.column_stack((np.cos(angle), np.sin(angle)))
    steps = round(duration * diameter / (SPEED * dt))
    if steps < 1:
        raise ValueError("Duration is too short for one step")
    stride = max(1, round(diameter / (20 * SPEED * dt)))
    initial = np.zeros((2, n, n))
    initial[0] = SPEED
    i, j = np.ogrid[:n, :n]
    initial[1] = 0.01 * SPEED * np.exp(-((i - (center[0] + diameter)) ** 2 + (j - n / 2) ** 2) / diameter**2)
    probe_x = n // 4 + 3 * diameter
    history = []
    pressure = None
    viscosity = SPEED * diameter / RE
    with wp.ScopedDevice(device):
        plan = wp.ibm.PressureProjector(n, inlet=True, backend="fft")
        grid = wp.ibm.make_grid_2d()
        u = wp.array(initial, dtype=wp.float64)
        markers = wp.array(surface, dtype=wp.float64)
        sampled, target = wp.empty_like(markers), wp.zeros_like(markers)
        gain = wp.array([np.pi * diameter / count], dtype=wp.float64)
        if reduced_velocity is None:
            tmp, delta = wp.empty_like(u), wp.empty_like(u)
            rhs = wp.empty((n, n), dtype=wp.float64)
            phi = wp.empty_like(rhs)
            impulse = wp.empty_like(markers)
            valid = wp.empty(markers.shape, dtype=wp.int32)
        else:
            displaced = np.pi * diameter**2 / 4
            mass = 10 * displaced
            omega = 2 * np.pi * SPEED / (diameter * reduced_velocity)
            damping, stiffness = 2 * 0.01 * mass * omega, mass * omega**2
            support = wp.array([mass - displaced, damping, stiffness], dtype=wp.float64)
            q = wp.zeros(1, dtype=wp.vec2d)
            nu = wp.array([viscosity], dtype=wp.float64)
            forces = wp.zeros((steps, 1), dtype=wp.float64)
            moving = wp.empty_like(markers)
            wp.launch(wp.ibm.compute_coupling_gain, 1, [support, dt, diameter / 2, count], [gain])

        if relaxation is not None:
            # The forward-only example builds a constant schedule once.
            gain = wp.array(relaxation[:, None] * gain.numpy()[0], dtype=wp.float64)
        for step in range(steps):
            record = (step + 1) % stride == 0 or step + 1 == steps
            if step == steps - 1:
                before = u.numpy().copy()
            if reduced_velocity is None:
                wp.launch(wp.ibm.predict_velocity, u.shape, [u, viscosity, dt, 1, 1], [tmp])
                plan(tmp, u, rhs=rhs, phi=phi)
                if step == steps - 1:
                    pressure = phi.numpy().copy() / dt
                if record:
                    total = np.zeros(2)
                for i in range(corrections):
                    wp.launch(gather, markers.shape, [u, markers, grid], [sampled])
                    factor = gain if relaxation is None else gain[i]
                    wp.launch(wp.ibm.compute_direct_forcing, markers.shape, [sampled, target, factor], [impulse])
                    if record:
                        total -= impulse.numpy().sum(axis=0)
                    delta.zero_()
                    wp.launch(scatter, markers.shape, [markers, impulse, grid], [delta, valid])
                    plan(delta, tmp, rhs=rhs, phi=phi)
                    wp.launch(wp.ibm.add_velocity_increment, u.shape, [u, tmp], [delta])
                    u, delta = delta, u
                    if step == steps - 1:
                        pressure += phi.numpy() / dt
                if record:
                    drag, lift = total / dt
                    y = 0.0
                    points = markers
                    if not valid.numpy().all():
                        raise ArithmeticError("Incomplete cylinder stencil")
            else:
                old = q
                u, q = wp.ibm.advance_coupled(
                    plan, u, q, markers, forces, step, support, nu, gain, dt, iters=corrections, cubic=cubic
                )
                if record:
                    y0, v0 = old.numpy()[0]
                    y, v = q.numpy()[0]
                    acceleration = (v - v0) / dt
                    lift = mass * acceleration + damping * (v + v0) / 2 + stiffness * (y + y0) / 2
                    drag = np.nan
                    moving.assign(surface + np.array([0.0, y0 + dt * v0]))
                    points = moving
                    target.assign(np.broadcast_to([0.0, v], surface.shape).copy())
            if record:
                wp.launch(gather, points.shape, [u, points, grid], [sampled])
                slip = np.sqrt(np.mean(np.sum((sampled.numpy() - target.numpy()) ** 2, axis=1))) / SPEED
                if not np.isfinite(slip):
                    raise ArithmeticError(f"Invalid velocity at step {step}")
                scale = 0.5 * SPEED**2 * diameter
                probe = u[1, probe_x : probe_x + 1, n // 2 : n // 2 + 1].numpy().item()
                history.append(
                    ((step + 1) * dt * SPEED / diameter, drag / scale, lift / scale, y / diameter, probe / SPEED, slip)
                )
                if on_sample is not None:
                    on_sample(history[-1], u)
        field = u.numpy().copy()
        left, right = n // 4 - diameter, n // 4 + diameter
        if reduced_velocity is None:
            balance = momentum_force(before, field, pressure, viscosity, dt, left, right)
            if not np.allclose(balance, [drag, lift], rtol=1e-8, atol=1e-10):
                raise ArithmeticError(f"Momentum imbalance: strip {balance}, markers {[drag, lift]}")
        else:
            # Pressure cancels in the periodic y budget. Compare the grid
            # reaction before adding the interior fluid momentum derivative.
            reaction = momentum_force(before, field, np.broadcast_to(0.0, (n, n)), viscosity, dt, left, right)[1]
            if not np.isclose(reaction, lift - displaced * acceleration, rtol=1e-8, atol=1e-10):
                raise ArithmeticError(f"Transverse momentum imbalance: strip {reaction}, lift {lift}")
        return np.array(history).T, field, surface, pressure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--reduced-velocity", type=float)
    parser.add_argument("--diameter", type=int, default=16, help="Grid cells across the cylinder")
    parser.add_argument("--domain", type=int, default=16, help="Box width in diameters")
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--corrections", type=int, default=4)
    parser.add_argument("--cubic", action="store_true", help="Pair cubic interpolation and spreading")
    args = parser.parse_args()
    data, _, _, _ = simulate(**vars(args))
    t, cd, cl, y, probe, slip = data[:, data[0] > 60]
    print("Wake frequency fD/U", peak_frequency(t, probe), "RMS slip/U", np.sqrt(np.mean(slip**2)))
    print(
        "Mean CD" if args.reduced_velocity is None else "A/D",
        cd.mean() if args.reduced_velocity is None else np.ptp(y) / 2,
    )
