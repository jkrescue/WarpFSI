"""One benchmark per process so Warp allocator high-water marks stay comparable."""

import argparse
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp

from warp_fsi import Solver


def measure(
    device, n, steps, repeats, variant, interval, advection="advective", shape=False
):
    if min(n, steps, repeats, interval) < 1:
        raise ValueError("Positive benchmark dimensions required")
    if shape:
        from examples.shape import evaluate

        advection = "conservative"
    s = Solver(
        device=device,
        advection=advection,
        n=n,
        diameter=n / 8,
        inlet=True,
        mode="coupled",
        axes="xy" if shape else "y",
        initial=[[0.0, 0.0], [0.21, 0.01]] if shape else (0.21, 0.01),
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
        if shape:
            j = evaluate(
                s.project,
                (s.u, s.q),
                [s.mass, 0.2, 0.3],
                s.nu,
                0.1,
                s.diameter / 2 * np.array([1.1, 1 / 1.1]),
                s.dt,
                round(np.pi * s.diameter / 0.75),
                steps,
                gradient=variant != "forward",
                interval=interval if variant == "segmented" else None,
            )
            g = None
            if variant != "forward":
                j, g = j
            state = []
        else:
            q, j, g = s.rollout(a, **opts)
            state = [q.y, q.velocity]
        wp.synchronize_device(s.device)
        elapsed = perf_counter() - start
        check = np.r_[state, j, g if g is not None else []]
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
        case="ellipse" if shape else "cylinder",
        variant=variant,
        interval=interval if variant == "segmented" else None,
        seconds=samples,
        median_s=median(samples),
        warp_pool_peak_bytes=high,
        state=state,
        cost=j,
        gradient=None if g is None else g.tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=["forward", "full", "segmented"])
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--shape",
        action="store_true",
        help="Benchmark seven sensitivities of a translating ellipse (conservative)",
    )
    for k, v in dict(n=96, steps=128, repeats=5, interval=8).items():
        p.add_argument("--" + k, type=int, default=v)
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    print(json.dumps(measure(**vars(p.parse_args())), allow_nan=False))
