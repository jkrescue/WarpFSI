"""Compare stationary-cylinder IBM impulse to an outer momentum-flux balance."""

import argparse
import json

import numpy as np
import warp as wp

from warp_fsi import Solver
from warp_fsi._projection import OutletProjection


class _PressureProbe(OutletProjection):
    """Sum pressure increments for one step without changing the projection."""

    def solve(self, rhs):
        phi = super().solve(rhs)
        self.total += phi
        return phi


def drag_balance(before, after, pressure, dt, nu, lo, hi):
    # Box covers x-momentum faces [lo,hi) in both dimensions. All data
    # below come from the flow; the IBM force and marker positions are absent.
    u, v = before

    def fx(i):
        a, b = u[i - 1, lo:hi], u[i, lo:hi]
        return np.sum(0.25 * (a + b) ** 2 - nu * (b - a) + pressure[i - 1, lo:hi])

    def fy(j):
        a, b = u[lo:hi, j - 1], u[lo:hi, j]
        return np.sum(
            0.25 * (a + b) * (v[lo - 1 : hi - 1, j] + v[lo:hi, j]) - nu * (b - a)
        )

    storage = (after[0, lo:hi, lo:hi] - u[lo:hi, lo:hi]).sum() / dt
    return float(fx(lo) - fx(hi) + fy(lo) - fy(hi) - storage)


def check(device, n=192, diameter=12, steps=4800, advection="advective"):
    if n < 6 * diameter or steps < 1:
        raise ValueError(
            "Require a domain wider than the control volumes and at least one step"
        )
    s = Solver(
        n=n, diameter=diameter, device=device, dt=1.0, inlet=True, advection=advection
    )
    with s._scope():
        probe = _PressureProbe(n, s.xp)
        # No pressure collection until the measured step.
        if steps > 1:
            s.rollout(np.zeros(steps - 1))
        before = s.u.numpy().copy()
        s.project = probe
        probe.total = s.xp.zeros((n, n), dtype=float)
        s.step()
        pressure = probe.total / s.dt
        if s.device.is_cuda:
            pressure = s.xp.asnumpy(pressure)
        after = s.u.numpy()
    force = s.diagnostics()["reaction_x"]
    values = [
        drag_balance(before, after, pressure, s.dt, s.nu, n // 2 - w, n // 2 + w)
        for w in (diameter, 2 * diameter)
    ]
    return dict(
        device=str(s.device),
        advection=advection,
        n=n,
        diameter=diameter,
        steps=steps,
        ibm=force,
        balance=values,
        relative_errors=[abs(x / force - 1) for x in values],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", default=4800, type=int)
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    print(json.dumps(check(**vars(p.parse_args())), indent=2))
