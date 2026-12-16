# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-area shape optimization for a translating, spring-mounted ellipse."""

import argparse
import json
from contextlib import nullcontext

import numpy as np

import warp as wp
import warp.ibm


@wp.kernel
def integrate(q: wp.array[wp.vec2d], old: wp.array[wp.float64], dt: wp.float64, out: wp.array[wp.float64]):
    out[0] = old[0] + dt * (q[0][0] * q[0][0] + q[1][0] * q[1][0])


def evaluate(
    plan,
    initial,
    material,
    viscosity,
    speed,
    axes,
    dt,
    count,
    steps,
    *,
    gradient=False,
    interval=None,
):
    """Fixed initial flow. Include running loss in the state to span tape boundaries."""
    with wp.ScopedDevice(plan.device):

        def variable(values):
            return wp.array(values, dtype=wp.float64, requires_grad=gradient)

        p = variable(material)
        nu = variable([viscosity])
        inlet = variable([speed])
        radii = variable(axes)
        markers = wp.empty((count, 2), dtype=wp.float64, requires_grad=gradient)
        weights = wp.empty(count, dtype=wp.float64, requires_grad=gradient)
        forces = wp.zeros((steps, 2), dtype=wp.float64)
        start = (*initial, wp.zeros(1, dtype=wp.float64))
        tape = wp.Tape() if gradient else None

        def advance(i, state, local):
            u, q, cost = state
            u, q = wp.ibm.advance_coupled(
                plan,
                u,
                q,
                markers,
                forces,
                i,
                p,
                nu,
                gain,
                dt,
                tape=local,
                inlet_speed=inlet,
            )
            total = wp.empty_like(cost, requires_grad=local is not None)
            wp.launch(integrate, 1, inputs=[q, cost, dt], outputs=[total])
            return u, q, total

        with tape or nullcontext():
            center = wp.vec2d(plan.n / 2, plan.n / 2)
            wp.launch(
                wp.ibm.sample_ellipse_markers,
                count,
                inputs=[center, radii],
                outputs=[markers, weights],
            )
            gain = wp.ibm.compute_marker_gains(p, dt, weights)
            if not gradient or interval is None:
                state = start
                for i in range(steps):
                    state = advance(i, state, tape)
        if gradient and interval is not None:
            state = wp.ibm.integrate_checkpointed(
                advance,
                start,
                steps,
                interval=interval,
                tape=tape,
                parameters=[p, nu, inlet, markers, gain],
            )
        loss = state[-1]
        value = float(loss.numpy()[0])
        if not np.isfinite(value):
            raise FloatingPointError("Invalid trajectory")
        if not gradient:
            return value
        tape.backward(loss=loss)
        g = np.concatenate([x.grad.numpy() for x in (radii, p, nu, inlet)])
        if not np.isfinite(g).all():
            raise FloatingPointError("Non-finite sensitivity")
        return value, g


def optimize(device="cuda:0", backend="warp", steps=64, iterations=4):
    n, radius = 48, 4.0
    plan = wp.ibm.PressureProjector(n, inlet=True, device=device, backend=backend)
    field = np.zeros((2, n, n))
    field[0] = 0.1
    initial = (
        wp.array(field, dtype=wp.float64, device=device),
        wp.array([[0.0, 0.0], [0.3, 0.0]], dtype=wp.vec2d, device=device),
    )

    def objective(z, grad=False):
        axes = radius * np.exp([z, -z])
        result = evaluate(
            plan,
            initial,
            [np.pi * radius**2, 0.2, 0.3],
            0.02,
            0.1,
            axes,
            0.5,
            32,
            steps,
            gradient=grad,
            interval=8,
        )
        if grad:
            value, g = result
            return value, g[0] * axes[0] - g[1] * axes[1]
        return result

    history = []
    z = 0.0
    for _ in range(iterations):
        value, d = objective(z, True)
        history.append([float(z), value])
        if abs(d) < 1.0e-12:
            break
        for h in 0.06 * 0.5 ** np.arange(10):
            trial = np.clip(z - h * np.sign(d), -0.18, 0.18)
            if trial == z:
                break
            if objective(trial) < value:
                z = trial
                break
        else:
            break
        if history[-1][0] == z:
            break
    if not history or z != history[-1][0]:
        history.append([float(z), objective(z)])
    return {"steps": steps, "axes": (radius * np.exp([z, -z])).tolist(), "history": history}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(optimize(device=args.device), indent=2))
