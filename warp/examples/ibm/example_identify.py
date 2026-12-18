# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parameter identification from synthetic terminal measurements."""

import argparse
import json
from contextlib import nullcontext

import numpy as np

import warp as wp
import warp.ibm


@wp.kernel
def mismatch(
    u: wp.array3d[wp.float64],
    q: wp.array[wp.vec2d],
    measured: wp.array3d[wp.float64],
    body: wp.array[wp.vec2d],
    loss: wp.array[wp.float64],
):
    k, i, j = wp.tid()
    # Five downstream columns. Neither the imposed inlet nor the fictitious
    # velocity inside the cylinder is available to the optimizer.
    error = u[k, 22 + 2 * i, 2 * j] - measured[k, i, j]
    wp.atomic_add(loss, 0, error * error)
    if i == 0 and j == 0:
        d = q[k][0] - body[k][0]
        wp.atomic_add(loss, 0, d * d)


def identify(device="cuda:0", backend="warp", iterations=24, interval=None, fit_inlet=False, *, noise=0.0, seed=0):
    """Fit positive parameters. Noise is a fraction of each observed array RMS."""
    if type(iterations) is not int or iterations < 1:
        raise ValueError("Expected a positive iteration count")
    n, radius, dt, steps = 32, 4.0, 0.5, 24
    count = round(2 * np.pi * radius / 0.75)
    angle = np.arange(count) * (2 * np.pi / count)
    initial = np.zeros((2, n, n))
    initial[0] = 0.1
    with wp.ScopedDevice(device):
        plan = wp.ibm.PressureProjector(n, inlet=True, backend=backend)
        markers = wp.array(
            n / 2 + radius * np.column_stack((np.cos(angle), np.sin(angle))),
            dtype=wp.float64,
        )
        forces = wp.zeros((steps, 2), dtype=wp.float64)
        u0 = wp.array(initial, dtype=wp.float64)
        q0 = wp.array([[0.07, -0.01], [0.4, 0.01]], dtype=wp.vec2d)

        def evaluate(x, target=None, gradient=False):
            stiffness, nu = np.exp(x[:2])
            speed = wp.array(
                [np.exp(x[2]) if fit_inlet else 0.1],
                dtype=wp.float64,
                requires_grad=gradient and fit_inlet,
            )
            p = wp.array(
                [np.pi * radius**2, 0.2, stiffness],
                dtype=wp.float64,
                requires_grad=gradient,
            )
            viscosity = wp.array([nu], dtype=wp.float64, requires_grad=gradient)
            gain = wp.empty(1, dtype=wp.float64, requires_grad=gradient)
            loss = wp.zeros(1, dtype=wp.float64, requires_grad=gradient)
            tape = wp.Tape() if gradient else None

            def step(i, state, local):
                return wp.ibm.advance_coupled(
                    plan,
                    *state,
                    markers,
                    forces,
                    i,
                    p,
                    viscosity,
                    gain,
                    dt,
                    tape=local,
                    inlet_speed=speed,
                )

            state = (u0, q0)
            with tape or nullcontext():
                wp.launch(
                    wp.ibm.compute_coupling_gain,
                    1,
                    inputs=[p, dt, radius, count],
                    outputs=[gain],
                )
                if not gradient or interval is None:
                    for i in range(steps):
                        state = step(i, state, tape)
            if gradient and interval is not None:
                state = wp.ibm.integrate_checkpointed(
                    step,
                    state,
                    steps,
                    interval=interval,
                    tape=tape,
                    parameters=[p, viscosity, gain, speed],
                )
            if target is None:
                return state
            with tape or nullcontext():
                wp.launch(mismatch, target[0].shape, inputs=[*state, *target], outputs=[loss])
            value = float(loss.numpy()[0])
            if not gradient:
                return value
            tape.backward(loss=loss)
            grad = [p.grad.numpy()[2], viscosity.grad.numpy()[0]]
            if fit_inlet:
                grad.append(speed.grad.numpy()[0])
            return value, np.exp(x) * grad

        names = ["stiffness", "viscosity", "inlet_speed"]
        size = 3 if fit_inlet else 2
        truth = [1.0, 0.02, 0.11][:size]
        flow, body = evaluate(np.log(truth))
        sensors = flow.numpy()[:, 22:31:2, ::2].copy()
        target = (wp.array(sensors, dtype=wp.float64), body)
        if not np.isfinite(noise) or noise < 0:
            raise ValueError("Expected a finite nonnegative noise fraction")
        if noise:
            rng = np.random.default_rng(seed)
            for array in target:
                data = array.numpy().copy()
                observed = data[:, 0] if array is target[1] else data
                observed += noise * np.sqrt(np.mean(observed**2)) * rng.standard_normal(observed.shape)
                array.assign(data)
        fit = minimize(
            evaluate,
            target,
            [0.6, 0.032, 0.085][:size],
            [0.2, 0.005, 0.06][:size],
            [3.0, 0.08, 0.14][:size],
            iterations,
        )
        return dict(parameters=names[:size], truth=truth, **fit)


def minimize(evaluate, target, initial_guess, lower, upper, iterations):
    x = np.log(initial_guess)
    # Inverse BFGS in log space.
    H = np.eye(len(x))
    last = None
    losses = []
    for _ in range(iterations):
        value, g = evaluate(x, target, True)
        losses.append(value)
        if not np.isfinite(g).all() or not np.isfinite(value):
            raise FloatingPointError("Invalid objective or gradient")
        if value < 1e-15:
            break
        if last is not None:
            dx, dg = x - last[0], g - last[1]
            curvature = dx @ dg
            if curvature > 1.0e-14:
                V = np.eye(len(x)) - np.outer(dx, dg) / curvature
                H = V @ H @ V.T + np.outer(dx, dx) / curvature
        last = x, g
        direction = -(H @ g)
        for scale in 0.5 ** np.arange(12):
            trial = np.clip(x + scale * direction, np.log(lower), np.log(upper))
            change = g @ (trial - x)
            if change < 0 and evaluate(trial, target) <= value + 1.0e-4 * change:
                x = trial
                break
        else:
            raise RuntimeError("No descent step found")
    if not losses or losses[-1] >= 1e-15:
        losses.append(evaluate(x, target))
    return {"initial": initial_guess, "estimate": np.exp(x).tolist(), "loss": losses}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--interval", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(identify(device=args.device, iterations=24, interval=args.interval, fit_inlet=True), indent=2))
