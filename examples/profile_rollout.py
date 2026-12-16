"""One benchmark per process so Warp allocator high-water marks stay comparable."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from warp_fsi import Solver


def measure(device, n, steps, repeats, variant, interval, advection="advective"):
    if min(n, steps, repeats, interval) < 1:
        raise ValueError("Positive benchmark dimensions required")
    s = Solver(
        device=device,
        advection=advection,
        n=n,
        diameter=n / 8,
        inlet=True,
        mode="coupled",
        initial=(0.21, 0.01),
    )
    a = 0.03 * np.sin(np.arange(steps) * 0.3)
    opts = dict(gradient=variant != "forward")
    if variant == "segmented":
        opts["checkpoint_interval"] = interval
    samples = []
    reference = None
    for i in range(repeats + 1):
        s.reset()
        wp.synchronize_device(s.device)
        start = perf_counter()
        q, j, g = s.rollout(a, **opts)
        wp.synchronize_device(s.device)
        elapsed = perf_counter() - start
        check = np.r_[q.y, q.velocity, j, g if g is not None else []]
        if i == 0:
            reference = check
        else:
            np.testing.assert_allclose(reference, check, atol=1e-10, rtol=1e-8)
            samples.append(elapsed)
    high = None
    if s.device.is_cuda and wp.is_mempool_enabled(s.device):
        high = wp.get_mempool_used_mem_high(s.device)
    return dict(
        device=s.device.name,
        advection=advection,
        platform=platform.machine(),
        warp=wp.__version__,
        backend=s.xp.__name__,
        backend_version=s.xp.__version__,
        n=n,
        steps=steps,
        variant=variant,
        interval=interval if variant == "segmented" else None,
        seconds=samples,
        median_s=median(samples),
        warp_pool_peak_bytes=high,
        state=[q.y, q.velocity],
        cost=j,
        gradient=None if g is None else g.tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=["forward", "full", "segmented"])
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--device", default="auto")
    for k, v in dict(n=96, steps=128, repeats=5, interval=8).items():
        p.add_argument("--" + k, type=int, default=v)
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    print(json.dumps(measure(**vars(p.parse_args())), allow_nan=False))
