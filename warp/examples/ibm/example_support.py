# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optimize the support of a transversely oscillating cylinder at Re=100."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np

import warp as wp
import warp.ibm

D = 32
N = 16 * D
U = 0.1
DT = 2.0
COUNT = round(np.pi * D)
STEPS = round(D / (U * DT))
K = 8
WEIGHTS = 1 / (0.8 + 0.75 * np.cos(np.pi * (np.arange(K) + 0.5) / K))
LOW, HIGH = np.log([0.9, 1.1])
HORIZON = 80
MAX_STEPS = 6
TOL = 1e-5


def projected(x, loss, g, scale=1.0):
    if not np.isfinite(loss) or loss <= 0 or not np.isfinite(g).all():
        raise ValueError("Invalid objective or derivative")
    return np.clip(x - scale * g / loss, LOW, HIGH)


def optimize(evaluate, x, record):
    for iteration in range(MAX_STEPS + 1):
        loss, g = evaluate(x, True)
        residual = np.linalg.norm(projected(x, loss, g) - x, ord=np.inf)
        row = {
            "shift": x.tolist(),
            "objective": loss,
            "gradient": g.tolist(),
            "residual": residual,
            "trials": [],
        }
        record(row)
        if residual <= TOL or iteration == MAX_STEPS:
            return x
        for scale in 0.5 ** np.arange(8):
            candidate = projected(x, loss, g, scale)
            value = evaluate(candidate, False)
            accepted = bool(value <= loss + 1e-4 * (g @ (candidate - x)))
            row["trials"].append({"scale": scale, "objective": value, "accepted": accepted})
            if accepted:
                x = candidate
                break
        else:
            raise RuntimeError("Backtracking failed")


@wp.kernel
def accumulate(
    old: wp.array[wp.float64],
    q: wp.array[wp.vec2d],
    factor: wp.float64,
    new: wp.array[wp.float64],
):
    new[0] = old[0] + factor * q[0][0] * q[0][0]


def support(shift, reduced_velocity=6.0):
    m = 10.0 * np.pi * D**2 / 4
    freq = 2 * np.pi * U / (D * reduced_velocity)
    return np.array(
        [
            m,
            2 * 0.01 * m * freq * np.exp(shift[1]),
            m * freq**2 * np.exp(shift[0]),
        ]
    )


@wp.kernel
def scale_gain(
    base: wp.array[wp.float64],
    weights: wp.array[wp.float64],
    out: wp.array2d[wp.float64],
):
    i = wp.tid()
    out[i, 0] = base[0] * weights[i]


def simulate(plan, horizon, shift=(0.0, 0.0), *, interval=0, history=False):
    """Return mean (y/D)^2 and either log-parameter gradients or t*, y/D, v/U, lift and slip history."""
    if horizon <= 0 or interval < 0 or (interval and history):
        raise ValueError("Use a positive duration and separate gradient and history runs")
    steps = round(horizon * STEPS)
    if not steps or not np.isclose(steps, horizon * STEPS, rtol=0, atol=1e-10):
        raise ValueError("Duration must span an integer number of steps")
    angle = np.arange(COUNT) * 2 * np.pi / COUNT
    surface = np.array([N / 4, N / 2]) + D / 2 * np.column_stack((np.cos(angle), np.sin(angle)))
    markers = wp.array(surface, dtype=wp.float64)
    field = np.zeros((2, N, N))
    field[0] = U
    i, j = np.ogrid[:N, :N]
    field[1] = 0.01 * U * np.exp(-((i - N / 4 - D) ** 2 + (j - N / 2) ** 2) / D**2)
    state = (
        wp.array(field, dtype=wp.float64),
        wp.zeros(1, dtype=wp.vec2d),
        wp.zeros(1, dtype=wp.float64),
    )
    params = support(shift)
    material = wp.array(params, dtype=wp.float64, requires_grad=bool(interval))
    gain = wp.empty(1, dtype=wp.float64, requires_grad=bool(interval))
    forces = wp.zeros((steps, 1), dtype=wp.float64)
    nu = wp.array([U * D / 100.0], dtype=wp.float64)
    tape = wp.Tape() if interval else None
    with tape if interval else nullcontext():
        wp.launch(wp.ibm.compute_coupling_gain, 1, [material, DT, D / 2, COUNT], [gain])

        factors = wp.array(WEIGHTS, dtype=wp.float64)
        gains = wp.empty((K, 1), dtype=wp.float64, requires_grad=bool(interval))
        wp.launch(scale_gain, K, [gain, factors], [gains])

    def step(k, inputs, local):
        u, q, loss = inputs
        u, q = wp.ibm.advance_coupled(plan, u, q, markers, forces, k, material, nu, gains, DT, iters=K, tape=local)
        total = wp.empty_like(loss, requires_grad=local is not None)
        wp.launch(accumulate, 1, [loss, q, 1 / (D * D * steps)], [total])
        return u, q, total

    if interval:
        _, _, loss = wp.ibm.integrate_checkpointed(
            step, state, steps, interval=interval, tape=tape, parameters=(material, gains)
        )
        tape.backward(loss=loss)
        gradient = (material.grad.numpy() * params)[[2, 1]]
        if not np.isfinite(gradient).all():
            raise ArithmeticError("Invalid gradient")
        return loss.numpy()[0], gradient

    rows = []
    m, c, k = params
    if history:
        moving = wp.empty_like(markers)
        sampled = wp.empty_like(markers)
        layout = wp.ibm.make_grid_2d()
        y0 = v0 = 0.0
    for idx in range(steps):
        state = step(idx, state, None)
        if history:
            u, q, _ = state
            y, v = q.numpy()[0]
            lift = m * (v - v0) / DT + c * (v + v0) / 2 + k * (y + y0) / 2
            moving.assign(surface + np.array([0, y0 + DT * v0]))
            wp.launch(wp.ibm.gather_mac2d_cubic, markers.shape, [u, moving, layout], [sampled])
            slip = sampled.numpy() - [0, v]
            rows.append(
                [
                    (idx + 1) / STEPS,
                    y / D,
                    v / U,
                    lift / (0.5 * D * U**2),
                    np.sqrt(np.mean(np.sum(slip**2, axis=1))) / U,
                ]
            )
            y0, v0 = y, v
    if not np.isfinite(state[0].numpy()).all() or not np.isfinite(rows).all():
        raise ArithmeticError("Invalid forward state")
    return state[2].numpy()[0], np.asarray(rows)


def frequency(t, y):
    z = y - y.mean()
    i = np.flatnonzero((z[:-1] <= 0) & (z[1:] > 0))
    if len(i) < 4 or np.ptp(y) < 1e-8:
        raise ValueError("Fewer than three resolved periods")
    crossings = t[i] - z[i] * np.diff(t)[i] / np.diff(z)[i]
    periods = np.diff(crossings)
    return 1 / periods.mean(), len(periods), periods.std() / periods.mean()


LIMITS = {
    "min_cycles": 8,
    "period_cv": 0.02,
    "amplitude_change": 0.02,
    "frequency_change": 0.01,
}


def window_stats(data, bounds, ur):
    start, stop = bounds
    t, y, _, _, slip = data[(data[:, 0] > start) & (data[:, 0] <= stop), :5].T
    f, cycles, cv = frequency(t, y)
    return {
        "window": bounds,
        "cycles": cycles,
        "period_cv": cv,
        "frequency": f,
        "frequency_ratio": ur * f,
        "amplitude": np.ptp(y) / 2,
        "slip_rms": np.sqrt(np.mean(slip**2)),
    }


def assess_windows(rows, limits):
    first, last = rows
    checks = {
        "cycles": min(r["cycles"] for r in rows) >= limits["min_cycles"],
        "period_cv": max(r["period_cv"] for r in rows) < limits["period_cv"],
    }
    drift = {}
    for metric in ("amplitude", "frequency"):
        drift[metric] = abs(last[metric] / first[metric] - 1)
        checks[metric] = drift[metric] < limits[metric + "_change"]
    return {
        "relative_change": drift,
        "checks": {k: bool(v) for k, v in checks.items()},
        "passed": all(checks.values()),
    }


def design(plan):
    """Minimize the first 80 convective units with bounded log stiffness and damping."""

    def evaluate(x, adjoint):
        value, g = simulate(plan, HORIZON, x, interval=32 if adjoint else 0)
        return (value, g) if adjoint else value

    def record(row):
        print(
            "ratios, objective, gradient, projected residual",
            np.exp(row["shift"]),
            row["objective"],
            row["gradient"],
            row["residual"],
            flush=True,
        )

    return optimize(evaluate, np.zeros(2), record)


def assess(data, ratios):
    """Check two consecutive windows using a common 720-unit horizon."""
    if data.shape != (720 * STEPS, 5) or not np.isfinite(data).all():
        raise ValueError("Expected 115200 finite samples with five columns")
    np.testing.assert_allclose(data[:, 0], np.arange(1, len(data) + 1) / STEPS, atol=1e-12, rtol=0)
    windows = [window_stats(data, b, 6 / np.sqrt(ratios[0])) for b in ((600, 660), (660, 720))]
    return {
        "held_out": np.mean(data[HORIZON * STEPS :, 1] ** 2),
        "amplitude": windows[-1]["amplitude"],
        "period_cv": [w["period_cv"] for w in windows],
        "windows": windows,
        **assess_windows(windows, LIMITS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validate", type=Path, help="Also run three 720-unit trajectories in a new output directory")
    args = parser.parse_args()
    with wp.ScopedDevice(args.device):
        plan = wp.ibm.PressureProjector(N, inlet=True, backend="fft")
        if args.validate:
            args.validate.mkdir(parents=True, exist_ok=False)
        ratios = np.exp(design(plan))
        print("Candidate", ratios)
        if args.validate:
            for label, r in [
                ("baseline", np.ones(2)),
                ("candidate", ratios),
                ("midpoint", np.array([(1 + ratios[0]) / 2, ratios[1]])),
            ]:
                _, data = simulate(plan, 720, np.log(r), history=True)
                np.savez(args.validate / (label + ".npz"), ratios=r, history=data)
                print(label, assess(data, r), flush=True)
