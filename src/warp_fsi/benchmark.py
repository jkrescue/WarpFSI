"""Portable fixed-cylinder regression. Report end-to-end time, including setup."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from .device import resolve
from .solver import Solver


def run(n=96, steps=30, iters=6, device="cuda:0"):
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be positive")
    model = Solver(device=device, n=n, iters=iters)
    initial = model.diagnostics()["slip"]
    model.rollout(np.zeros(steps))
    r = model.diagnostics()
    return dict(
        device=str(model.device),
        backend=model.xp.__name__,
        backend_version=model.xp.__version__,
        n=n,
        steps=steps,
        iters=iters,
        Re0=0.1 * n / 4 / model.nu,
        initial_slip=initial,
        final_slip=r["slip"],
        max_div=r["max_div"],
        mean_u=r["mean_u"],
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n", type=int, default=96)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if args.steps < 1:
        parser.error("steps must be positive")
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    dev = resolve(args.device)

    def measure(steps):
        return run(args.n, steps, args.iters, str(dev))

    measure(1)
    times = []
    for _ in range(args.repeat):
        wp.synchronize_device(dev)
        start = perf_counter()
        row = measure(args.steps)
        wp.synchronize_device(dev)
        times.append(perf_counter() - start)
    row.update(
        hardware=dev.name,
        warp=wp.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        seconds=times,
        median_seconds=median(times),
    )
    report = json.dumps(row, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x") as f:
            print(report, file=f)
    print(report)
