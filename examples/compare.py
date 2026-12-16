"""Benchmark each mode in a fresh interpreter and cross-check numerical outputs."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def compare(device, n, steps, interval, repeats, advection="advective"):
    script = Path(__file__).with_name("profile_rollout.py")
    result = {}
    for variant in ("forward", "full", "segmented"):
        args = [
            sys.executable,
            str(script),
            variant,
            "--advection",
            advection,
            "--device",
            device,
            "--n",
            str(n),
            "--steps",
            str(steps),
            "--interval",
            str(interval),
            "--repeats",
            str(repeats),
        ]
        result[variant] = json.loads(subprocess.check_output(args, text=True))
    a, b = result["full"], result["segmented"]
    for key in ("state", "cost"):
        for case in (a, b):
            np.testing.assert_allclose(
                case[key], result["forward"][key], rtol=1e-9, atol=1e-11
            )
    np.testing.assert_allclose(a["gradient"], b["gradient"], rtol=1e-8, atol=1e-10)
    result["gradient_max_error"] = float(
        np.max(np.abs(np.subtract(a["gradient"], b["gradient"])))
    )
    result["time_ratio"] = b["median_s"] / a["median_s"]
    if a["warp_pool_peak_bytes"]:
        result["pool_ratio"] = b["warp_pool_peak_bytes"] / a["warp_pool_peak_bytes"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--device", default="cuda:0")
    for k, v in dict(n=96, steps=128, interval=8, repeats=5).items():
        p.add_argument("--" + k, type=int, default=v)
    print(json.dumps(compare(**vars(p.parse_args())), allow_nan=False, indent=2))
