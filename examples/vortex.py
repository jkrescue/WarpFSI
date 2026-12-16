"""Taylor-Green decay on a periodic MAC grid, fixed Re and nondimensional duration."""

import argparse
import json

import numpy as np
import warp as wp

from warp_fsi import Solver


def decay(n, device, advection="advective"):
    k = 2 * np.pi / n
    x, y = np.indices((n, n)) * k
    u = 0.1 * np.stack([np.sin(x) * np.cos(y + k / 2), -np.cos(x + k / 2) * np.sin(y)])
    s = Solver(mode="fluid", advection=advection, n=n, dt=16 / n, device=device)
    s.reset(field=u)
    s.rollout(np.zeros(n * n // 16))
    exact = u * np.exp(-2 * s.nu * k * k * s.state.time)
    return float(np.linalg.norm(s.u.numpy() - exact) / np.linalg.norm(exact))


if __name__ == "__main__":
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps({n: decay(n, args.device, args.advection) for n in (32, 64, 128)}))
