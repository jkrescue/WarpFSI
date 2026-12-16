"""Stationary cylinder, uniform inlet, pressure outlet, periodic lateral faces."""

import argparse
import json

import numpy as np
import warp as wp

from warp_fsi import Solver


def measure(s):
    d = s.diameter
    diag = s.diagnostics()
    u = s.u.numpy()[0]
    line = u[:, (s.n - 1) // 2 : s.n // 2 + 1].mean(axis=1)
    start = (s.n + d) / 2
    crossings = np.flatnonzero(
        (line[:-1] < 0) & (line[1:] >= 0) & (np.arange(s.n - 1) >= start)
    )
    length = None
    if len(crossings) == 1 and s.reynolds < 80:
        k = crossings[0]
        length = float((k - line[k] / (line[k + 1] - line[k]) - start) / d)
    return dict(
        t=s.state.time * 0.1 / d,
        cd=diag["reaction_x"] / (0.005 * d),
        cl=diag["reaction_y"] / (0.005 * d),
        recirculation=length,
        slip=diag["slip"],
        div=diag["max_div"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--device", default="auto")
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
    p.add_argument("--spacing", type=float, default=1.5)
    p.add_argument("--phase", type=float, default=0.0)
    a = p.parse_args()
    if a.n % 2:
        p.error("Use even n to sample the two faces around the centreline")
    if min(a.samples, a.periods, a.iters) < 1:
        p.error("Require positive samples, periods and iters")
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    s = Solver(
        device=a.device,
        n=a.n,
        diameter=a.diameter,
        dt=a.dt,
        inlet=True,
        iters=a.iters,
        advection=a.advection,
        marker_spacing=a.spacing,
        marker_phase=a.phase,
        reynolds=a.re,
    )
    if a.re >= 80:
        # Small, localized wake perturbation to break discrete mirror symmetry.
        i, j = np.indices((a.n, a.n))
        field = np.zeros((2, a.n, a.n))
        field[0] = 0.1
        field[1] = 0.002 * np.exp(
            -((i + 0.5 - a.n / 2 - a.diameter) ** 2 + (j - a.n / 2) ** 2)
            / a.diameter**2
        )
        s.reset(field=field)
    stride = max(1, round(a.diameter / (0.1 * a.dt * a.samples)))
    for _ in range(a.periods * a.samples):
        s.rollout(np.zeros(stride))
        print(json.dumps(measure(s), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
