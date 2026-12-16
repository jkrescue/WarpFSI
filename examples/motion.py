"""Cylinder excitation, free response or bounded velocity feedback in lattice units."""

import argparse
import json

import numpy as np
import warp as wp

from warp_fsi import Solver


def trace(
    case,
    device,
    n=192,
    d=12,
    ur=6.0,
    re=100.0,
    dt=0.8,
    cycles=14,
    iters=6,
    advection="advective",
    interpolation="linear",
    probe=False,
    spacing=1.5,
):
    if probe and (n % 2 or 2.5 * d >= n / 2 or not float(2.5 * d).is_integer()):
        raise ValueError(
            "The centerline probe requires even n and an integer 2.5D inside the domain"
        )
    speed = 0.1
    omega = 2 * np.pi * speed / (d * ur)
    mass = np.pi * (d / 2) ** 2
    imposed = case == "forced"
    s = Solver(
        device=device,
        advection=advection,
        interpolation=interpolation,
        marker_spacing=spacing,
        n=n,
        iters=iters,
        diameter=d,
        inlet=True,
        reynolds=re,
        dt=dt,
        mode="prescribed" if imposed else "coupled",
        mass=mass,
        stiffness=2 * mass * omega**2,
        initial=(0.0, 0.0) if imposed else (0.05 * d, 0.0),
    )
    stride = max(1, round(2 * np.pi / (omega * dt * 50)))
    for _ in range(round(cycles * 2 * np.pi / (omega * dt * stride))):
        if imposed:
            times = s.state.time + np.arange(stride + 1) * dt
            force = np.diff(0.1 * d * np.sin(omega * times)) / dt
        else:
            control = (
                -0.4 * mass * omega * s.state.velocity if case == "feedback" else 0.0
            )
            force = np.full(stride, np.clip(control, -1, 1))
        state, _, _ = s.rollout(force)
        data = s.diagnostics()
        row = dict(
            t=state.time * speed / d,
            y=state.y / d,
            v=state.velocity / speed,
            action=None if imposed else float(force[0]),
            reaction=data["reaction_y"],
            slip=data["slip"],
            div=data["max_div"],
        )
        if probe:
            # Centerline v at 2.5D downstream, averaged across the two MAC faces.
            i = round(n / 2 + 2.5 * d)
            row["wake_v"] = float(
                s.u[1, i - 1 : i + 1, n // 2 : n // 2 + 1].numpy().mean() / speed
            )
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["forced", "free", "feedback"])
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--interpolation", choices=["linear", "cubic"], default="linear")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--spacing", type=float, default=1.5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cycles", type=int, default=14)
    p.add_argument("--iters", type=int, default=6)
    p.add_argument("--ur", type=float, default=6.0)
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    args = p.parse_args()
    if args.cycles < 1 or not np.isfinite(args.ur) or args.ur <= 0:
        p.error("cycles and ur must be positive")
    for row in trace(**vars(args)):
        print(json.dumps(row, allow_nan=False), flush=True)
