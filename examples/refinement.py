"""Compare interpolation error on smooth data and slip on a fixed cylinder."""

import argparse
import json
from time import perf_counter

import numpy as np
import warp as wp

from warp_fsi import Solver, flow, ibm


def smooth(n, scheme, device):
    """Sample both staggered components including the periodic seam."""

    def exact(x, y):
        return np.sin(2 * np.pi * x) * np.cos(4 * np.pi * y)

    i, j = np.indices((n, n))
    data = np.stack([exact(i / n, (j + 0.5) / n), exact((i + 0.5) / n, j / n)])
    x, y = np.random.default_rng(253).uniform([0.2, -0.2], [0.8, 1.2], size=(4096, 2)).T
    with wp.ScopedDevice(device):
        u = wp.array(data, dtype=wp.float64)
        points = wp.array(np.column_stack((x, y)), dtype=wp.float64)
        out = wp.empty_like(points)
        grid = ibm.grid2d(spacing=(1 / n, 1 / n))
        kernel = {"linear": ibm.gather_mac2d, "cubic": ibm.gather_cubic_mac2d}[scheme]
        wp.launch(kernel, points.shape, inputs=[u, points, grid], outputs=[out])
        return float(np.sqrt(np.mean((out.numpy() - exact(x, y)[:, None]) ** 2)))


def cylinder(device, scheme, steps):
    model = Solver(
        device=device, n=192, diameter=12, dt=1.0, inlet=True, interpolation=scheme
    )
    model.step()
    model.reset()
    start = perf_counter()
    model.rollout(np.zeros(steps))
    wp.synchronize_device(device)
    elapsed = perf_counter() - start
    return dict(seconds=elapsed, **model.diagnostics(), wake=model.wake())


def projection(n, device):
    """Time the public projection, excluding setup and host transfers."""
    with wp.ScopedDevice(device):
        a = np.random.default_rng(471).normal(size=(2, n, n))
        u = wp.array(a, dtype=wp.float64)
        out = wp.empty_like(u)
        rhs = wp.empty((n, n), dtype=wp.float64)
        phi = wp.empty_like(rhs)
        result = {}
        fields = []
        for backend in ("fft", "warp"):
            plan = flow.Projector(n, inlet=True, backend=backend)
            plan(u, out, rhs=rhs, phi=phi)
            wp.synchronize_device(device)
            times = []
            for _ in range(5):
                start = perf_counter()
                for _ in range(50):
                    plan(u, out, rhs=rhs, phi=phi)
                wp.synchronize_device(device)
                times.append((perf_counter() - start) * 1e6 / 50)
            result[backend + "_us"] = float(np.median(times))
            fields.append(out.numpy().copy())
        result["max_diff"] = float(np.max(np.abs(fields[0] - fields[1])))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=4800)
    args = parser.parse_args()
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    levels = [16, 32, 64, 128]
    result = dict(
        device=wp.get_device(args.device).name,
        warp=wp.__version__,
        levels=levels,
        steps=args.steps,
    )
    for scheme in ("linear", "cubic"):
        errors = [smooth(n, scheme, args.device) for n in levels]
        result[scheme] = dict(
            rms=errors,
            order=(-np.diff(np.log2(errors))).tolist(),
            cylinder=cylinder(args.device, scheme, args.steps),
        )
    result["projection"] = {
        str(n): projection(n, args.device) for n in [32, 64, 96, 128, 192, 256]
    }
    print(json.dumps(result, indent=2, allow_nan=False))
