# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Transient rotating annulus: check velocity against a radial solution and time CUDA graph replay."""

import argparse
import json
import time

import numpy as np

import warp as wp
from warp.examples.ibm.example_mixer import PeriodicFlow

SPEED = 0.04
RE = 40
TAU = 0.025


def reference(tau, cells=512):
    """Solve the axisymmetric swirl equation with wall speed one from rest."""
    r = np.linspace(1.0, 2.0, cells + 1)
    v = np.zeros_like(r)
    v[0] = 1
    steps = int(np.ceil(tau * cells**2 / 0.45))
    dt = tau / steps
    inner = r[1:-1]
    left = dt * (cells**2 - 0.5 * cells / inner)
    right = dt * (cells**2 + 0.5 * cells / inner)
    diag = 1 - 2 * dt * cells**2 - dt / inner**2
    for _ in range(steps):
        v[1:-1] = left * v[:-2] + diag * v[1:-1] + right * v[2:]
    return r, v


def boundaries(h):
    parts = []
    for radius, speed in ((h, SPEED), (2 * h, 0.0)):
        count = round(2 * np.pi * radius)
        angle = np.arange(count) * 2 * np.pi / count
        unit = np.column_stack((np.cos(angle), np.sin(angle)))
        parts.append((radius * unit + 3 * h, speed * unit[:, ::-1] * [-1, 1]))
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


def errors(raw, h):
    """Compare tangential speed in the open gap and track radial leakage separately."""
    u, v = [0.5 * (a + np.roll(a, -1, axis=i)) for i, a in enumerate(raw)]
    x, y = (np.indices((6 * h, 6 * h)) + 0.5 - 3 * h) / h
    r = np.hypot(x, y)
    gap = (r > 1) & (r < 2)
    exact = np.interp(r[gap], *reference(TAU))
    tangent = (x * v - y * u)[gap] / (r[gap] * SPEED)
    radial = (x * u + y * v)[gap] / (r[gap] * SPEED)
    return np.linalg.norm(tangent - exact) / np.linalg.norm(exact), np.sqrt(np.mean(radial**2))


def benchmark(h, basis="catmull_rom"):
    points, target = boundaries(h)
    flow = PeriodicFlow(np.zeros((2, 6 * h, 6 * h)), len(points), SPEED * h / RE, 4, basis=basis)
    flow.points.assign(points)
    flow.target.assign(target)
    steps = round(TAU * RE * h / SPEED)
    for _ in range(4):
        flow.step_device()
    wp.synchronize_device()
    with wp.ScopedCapture() as capture:
        flow.step_device()

    def run(graph):
        flow.u.zero_()
        wp.synchronize_device()
        start = time.perf_counter()
        for _ in range(steps):
            if graph:
                wp.capture_launch(capture.graph)
            else:
                flow.step_device()
        wp.synchronize_device()
        elapsed = time.perf_counter() - start
        field = flow.u.numpy().copy()
        if not flow.valid.numpy().all() or not np.isfinite(field).all():
            raise ArithmeticError("Invalid marker stencil or velocity")
        return elapsed, field

    # Warm up both paths before measuring six alternating pairs.
    _, baseline = run(False)
    _, replay = run(True)
    np.testing.assert_allclose(replay, baseline, rtol=0, atol=1e-9 * SPEED)
    eager = []
    times = []
    for pair in range(6):
        for graph in (False, True) if pair % 2 == 0 else (True, False):
            seconds, field = run(graph)
            np.testing.assert_allclose(field, baseline, rtol=0, atol=1e-9 * SPEED)
            (times if graph else eager).append(seconds)
    tangential, radial = errors(baseline, h)
    return {
        "gap": h,
        "basis": basis,
        "steps": steps,
        "tangential_l2": tangential,
        "radial_rms": radial,
        "eager_seconds": eager,
        "eager_quartiles_s": np.percentile(eager, [25, 50, 75]).tolist(),
        "speedup": float(np.median(eager) / np.median(times)),
        "seconds": times,
        "quartiles_s": np.percentile(times, [25, 50, 75]).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gap", type=int, choices=(32, 64, 128), nargs="+", default=[32, 64, 128])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--basis", choices=("linear", "catmull_rom", "peskin4"), default="catmull_rom")
    args = parser.parse_args()
    with wp.ScopedDevice(args.device):
        if not wp.get_device().is_cuda:
            parser.error("CUDA graph replay requires a CUDA device")
        for gap in args.gap:
            print(json.dumps(benchmark(gap, args.basis), allow_nan=False), flush=True)
