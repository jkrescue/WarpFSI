"""Portable fixed-cylinder regression. Report end-to-end time, including setup."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from .cylinder import run
from .device import resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n", type=int, default=96)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    if args.repeat < 1:
        parser.error("repeat must be positive")
    if args.steps < 1:
        parser.error("steps must be positive")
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
