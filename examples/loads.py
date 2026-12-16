"""Compare cylinder IBM impulse to an outer momentum-flux balance."""

import argparse
import json

import numpy as np
import warp as wp

from warp_fsi import Solver, flow, ibm


class _PressureProbe(flow.Projector):
    """Sum pressure increments for one step without changing the projection."""

    total = None

    def solve(self, rhs):
        phi = super().solve(rhs)
        if self.total is not None:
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
        probe = _PressureProbe(n, device=s.device, inlet=True)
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


def disk_rule(diameter, order):
    """Area quadrature in body coordinates, Gaussian radial and periodic angular."""
    z, w = np.polynomial.legendre.leggauss(order)
    r = diameter * (z + 1) / 4
    count = 6 * order
    theta = 2 * np.pi * np.arange(count) / count
    offsets = r[:, None, None] * np.column_stack([np.cos(theta), np.sin(theta)])
    weights = np.repeat(w * r * (diameter / 4) * (2 * np.pi / count), count)
    return offsets.reshape(-1, 2), weights


def interior(s, rule):
    offsets, weights = rule
    points = wp.array(offsets + [s.n / 2, s.n / 2 + s.state.y], dtype=wp.float64)
    values = wp.empty_like(points)
    wp.launch(
        ibm.gather_cubic_mac2d,
        points.shape,
        inputs=[s.u, points, ibm.grid2d()],
        outputs=[values],
    )
    return float(weights @ values.numpy()[:, 1])


def harmonic(phase, values):
    """First harmonic A sin(phase + offset), relative to displacement."""
    a, b = np.linalg.lstsq(
        np.column_stack([np.sin(phase), np.cos(phase)]), values, rcond=None
    )[0]
    return dict(
        amplitude=float(np.hypot(a, b)), phase_deg=float(np.degrees(np.arctan2(b, a)))
    )


def oscillating(device, advection, spacing, *, d=12, cycles=12):
    """Prescribe y/D=0.1 sin(2 pi t U/(6D)). Measure one step at each sample."""
    if cycles < 2 or cycles % 2 or type(d) is not int or d < 8 or d % 2:
        raise ValueError("Use even cycles >= 2 and even diameter >= 8")
    n = 16 * d
    dt = 0.8
    period = 75 * d
    stride = period // 50
    s = Solver(
        device=device,
        n=n,
        diameter=d,
        reynolds=100.0,
        dt=dt,
        inlet=True,
        mode="prescribed",
        advection=advection,
        marker_spacing=spacing,
        interpolation="cubic",
    )
    angle = 2 * np.pi * np.arange(period * cycles + 1) / period
    actions = np.diff(0.1 * d * np.sin(angle)) / dt
    rules = [disk_rule(d, k) for k in (12, 24)]
    rows = []
    with s._scope():
        first = len(actions) // 2
        s.rollout(actions[:first])
        probe = _PressureProbe(n, device=s.device, inlet=True)
        s.project = probe
        for end in range(first + stride, len(actions) + 1, stride):
            s.rollout(actions[end - stride : end - 1])
            before = s.u.numpy().copy()
            prev = [interior(s, r) for r in rules]
            old = s.state.velocity
            probe.total = s.xp.zeros((n, n), dtype=float)
            s.step(actions[end - 1])
            after = s.u.numpy()
            pressure = probe.total / dt
            probe.total = None
            if s.device.is_cuda:
                pressure = s.xp.asnumpy(pressure)
            # Swap the axes and velocity components to balance transverse momentum.
            box = [
                drag_balance(
                    before[::-1].transpose(0, 2, 1),
                    after[::-1].transpose(0, 2, 1),
                    pressure.T,
                    dt,
                    s.nu,
                    n // 2 - w,
                    n // 2 + w,
                )
                for w in (d, 2 * d)
            ]
            raw = s.reaction()["reaction_y"]
            rigid = raw + np.pi * (d / 2) ** 2 * (s.state.velocity - old) / dt
            integral = [raw + (interior(s, r) - p) / dt for r, p in zip(rules, prev)]
            rows.append([raw, *box, rigid, *integral, s.wall_slip()["total"]])
    raw, small, large, rigid, low, high, slip = np.asarray(rows).T
    scale = 0.005 * d
    phase = angle[first + stride :: stride]
    return dict(
        samples=len(rows),
        peak_wall_slip=float(max(slip)),
        balance_error_cl=[float(max(abs(raw - x)) / scale) for x in (small, large)],
        quadrature_error_cl=float(max(abs(low - high)) / scale),
        rigid_difference_rms_cl=float(np.sqrt(np.mean((rigid - high) ** 2)) / scale),
        raw=harmonic(phase, raw / scale),
        rigid=harmonic(phase, rigid / scale),
        integrated=harmonic(phase, high / scale),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", default=4800, type=int)
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    print(json.dumps(check(**vars(p.parse_args())), indent=2))
