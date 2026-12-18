# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Viscous startup past a tilted torus in a periodic cube, in lattice units."""

import argparse

import numpy as np

import warp as wp
from warp.examples.ibm._volume import Field, PeriodicFlow, face, real


@wp.kernel
def torus(distance: Field):
    i, j, k = wp.tid()
    n = distance.shape[0]
    axis = wp.vec3d(real(0.8), real(-0.6), real(0.0))
    d = wp.vec3d()
    for c in range(3):
        x = face(i, j, k, c, n)
        z = wp.dot(x, axis)
        r = wp.length(x - z * axis) - real(0.13) * real(n)
        d[c] = wp.sqrt(r * r + z * z) - real(0.05) * real(n)
    distance[i, j, k] = d


def wall_residual(u):
    """Area-weighted RMS speed and normal speed at the geometric surface."""
    n = len(u)
    a, b = np.meshgrid(2 * np.pi * (np.arange(128) + 0.37) / 128, 2 * np.pi * (np.arange(48) + 0.41) / 48)
    a, b = a.ravel()[:, None], b.ravel()[:, None]
    radial = np.cos(a) * [0.6, 0.8, 0] + np.sin(a) * [0, 0, 1]
    normal = np.cos(b) * radial + np.sin(b) * [0.8, -0.6, 0]
    points = (0.5 + 0.13 * radial + 0.05 * normal) * n
    weights = (0.13 + 0.05 * np.cos(b)).ravel()
    sampled = np.zeros_like(points)
    for c in range(3):
        x = points - 0.5 + 0.5 * np.eye(3)[c]
        lo = np.floor(x).astype(int)
        for offset in np.ndindex(2, 2, 2):
            w = np.prod(1 - np.abs(x - lo - offset), axis=1)
            i, j, k = (lo + offset).T
            sampled[:, c] += w * u[i, j, k, c]
    speed = np.sum(sampled**2, axis=1)
    penetration = np.sum(sampled * normal, axis=1) ** 2
    return np.sqrt(np.average([speed, penetration], axis=1, weights=weights))


def simulate(n=64, steps=128, corrections=3):
    if n < 16 or steps < 1 or corrections < 1:
        raise ValueError("Use n >= 16 and positive steps and corrections")
    flow = PeriodicFlow(n)
    distance = wp.empty(flow.shape, dtype=wp.vec3d)
    wall = wp.zeros_like(distance)
    wp.launch(torus, flow.shape, outputs=[distance])
    speed = 0.08
    nu = speed * 0.1 * n / 40.0
    # Screen the uniform initial state. Local velocities can grow near the wall.
    if speed**2 > 2 * nu or 6 * nu > 1:
        raise ValueError("Initial flow exceeds the centered Euler stability limits")
    u = wp.full(flow.shape, value=wp.vec3d(speed, 0.0, 0.0), dtype=wp.vec3d)
    for _ in range(steps):
        u = flow.step(u, nu, distance, wall, corrections)
    field = u.numpy() / speed
    if not np.isfinite(field).all():
        raise FloatingPointError("Nonfinite torus velocity")
    return field


def divergence(u):
    return sum(np.roll(u[..., a], -1, axis=a) - u[..., a] for a in range(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with wp.ScopedDevice(args.device):
        for count in (1, 3):
            field = simulate(corrections=count)
            print(count, wall_residual(field), np.max(np.abs(divergence(field))))
