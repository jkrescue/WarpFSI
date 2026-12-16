"""Stationary cylinder, uniform inlet, pressure outlet, periodic lateral faces."""

import argparse
import json

import numpy as np
import warp as wp

from warp_fsi import Solver


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--device", default="cuda:0")
    for name, value in [
        ("n", 192),
        ("diameter", 12),
        ("iters", 6),
        ("periods", 40),
        ("samples", 1),
    ]:
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--re", type=float, default=40.0)
    p.add_argument("--interpolation", choices=["linear", "cubic"], default="linear")
    p.add_argument("--spacing", type=float, default=1.5)
    p.add_argument("--phase", type=float, default=0.0)
    p.add_argument(
        "--wall-samples",
        type=int,
        default=0,
        help="Sample slip on the physical circle at the final time",
    )
    p.add_argument(
        "--inset",
        type=float,
        default=0.0,
        help="Diagnostic inward offset in grid cells, with unchanged nominal diameter",
    )
    a = p.parse_args()
    if a.n % 2:
        p.error("Use even n to sample the two faces around the centreline")
    if min(a.samples, a.periods, a.iters) < 1:
        p.error("Require positive samples, periods and iters")
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    for row in trace(**vars(a)):
        print(json.dumps(row, allow_nan=False), flush=True)


def trace(
    *,
    device,
    n=192,
    diameter=12,
    dt=1.0,
    iters=6,
    advection="advective",
    spacing=1.5,
    phase=0.0,
    interpolation="linear",
    re=40.0,
    samples=1,
    periods=40,
    wall_samples=0,
    inset=0.0,
):
    if not 0 <= inset <= 0.5 or (inset and not wall_samples):
        raise ValueError(
            "Inset requires independent wall probes and must lie in [0, 0.5]"
        )
    if wall_samples and (type(wall_samples) is not int or wall_samples < 4):
        raise ValueError("Expected at least four wall samples")
    s = Solver(
        device=device,
        n=n,
        diameter=diameter,
        dt=dt,
        inlet=True,
        iters=iters,
        advection=advection,
        marker_spacing=spacing,
        interpolation=interpolation,
        marker_phase=phase,
        reynolds=re,
    )
    if inset:
        # Isolated sensitivity test. Keep marker count, quadrature, Re and
        # measurement radius fixed. Never save this modified state for restart.
        s.markers.assign(
            n / 2 + (s.markers.numpy() - n / 2) * (1 - 2 * inset / diameter)
        )
    if re >= 80:
        # Small, localized wake perturbation to break discrete mirror symmetry.
        i, j = np.indices((n, n))
        field = np.zeros((2, n, n))
        field[0] = 0.1
        field[1] = 0.002 * np.exp(
            -((i + 0.5 - n / 2 - diameter) ** 2 + (j - n / 2) ** 2) / diameter**2
        )
        s.reset(field=field)
    stride = max(1, round(diameter / (0.1 * dt * samples)))
    for step in range(1, periods * samples + 1):
        s.rollout(np.zeros(stride))
        row = s.wake()
        if wall_samples and step == periods * samples:
            row["wall_slip"] = s.wall_slip(wall_samples)
        yield row


if __name__ == "__main__":
    main()
