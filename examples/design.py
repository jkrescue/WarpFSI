"""Parameter identification from analytical or simulated terminal measurements."""

import argparse
import json
from contextlib import nullcontext

import numpy as np
import warp as wp

from warp_fsi import checkpointed, coupled_step, flow, structure


@wp.kernel
def mismatch(
    u: flow.Field,
    q: structure.Body,
    measured: flow.Field,
    body: structure.Body,
    loss: structure.Vector,
):
    k, i, j = wp.tid()
    error = u[k, i, j] - measured[k, i, j]
    wp.atomic_add(loss, 0, error * error)
    if i == 0 and j == 0:
        d = q[k][0] - body[k][0]
        wp.atomic_add(loss, 0, d * d)


def identify(
    device="cuda:0", backend="warp", iterations=14, interval=None, fit_inlet=False
):
    """Fit positive parameters in log coordinates with backtracking."""
    n, radius, dt, steps = 32, 4.0, 0.5, 24
    count = round(2 * np.pi * radius / 0.75)
    angle = np.arange(count) * (2 * np.pi / count)
    initial = np.zeros((2, n, n))
    initial[0] = 0.1
    with wp.ScopedDevice(device):
        plan = flow.Projector(n, inlet=True, backend=backend)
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
                return coupled_step(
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
                    structure.coupling_gain,
                    1,
                    inputs=[p, dt, radius, count],
                    outputs=[gain],
                )
                if not gradient or interval is None:
                    for i in range(steps):
                        state = step(i, state, tape)
            if gradient and interval is not None:
                state = checkpointed(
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
                wp.launch(
                    mismatch, state[0].shape, inputs=[*state, *target], outputs=[loss]
                )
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
        truth = [1.0, 0.02, 0.1][:size]
        target = evaluate(np.log(truth))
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
    return dict(
        initial=initial_guess,
        estimate=np.exp(x).tolist(),
        loss=losses,
    )


@wp.kernel
def shear_error(u: flow.Field, target: wp.float64, loss: structure.Vector):
    d = u[0, 0, u.shape[2] // 4] - target
    loss[0] = d * d


@wp.kernel
def spring_error(q: structure.Body, target: wp.float64, loss: structure.Vector):
    d = q[0][0] - target
    loss[0] = d * d


def analytic_inverse(case, device="cuda:0", interval=None, steps=32):
    """Fit a discrete model to a continuum observation with known discretization bias."""
    if case not in ("fluid", "solid") or type(steps) is not int or steps < 8:
        raise ValueError("Expected fluid or solid and at least eight steps")
    fluid = case == "fluid"
    dt = (16.0 if fluid else 2.0) / steps
    if fluid:
        # Periodic shear has zero advection and is divergence-free.
        n = 16
        truth = 0.04
        target = np.exp(-truth * (2 * np.pi / n) ** 2 * steps * dt)
        expected = (1 - target ** (1 / steps)) / (4 * dt * np.sin(np.pi / n) ** 2)
        field = np.zeros((2, n, n))
        field[0] = np.sin(2 * np.pi * np.arange(n) / n)
    else:
        truth = 0.5
        target = np.cos(np.sqrt(truth / 2) * steps * dt)
        expected = 2 * (2 * np.tan(np.arccos(target) / (2 * steps)) / dt) ** 2
    with wp.ScopedDevice(device):
        start = (
            wp.array(field, dtype=wp.float64)
            if fluid
            else wp.array([[1.0, 0.0]], dtype=wp.vec2d)
        )
        forces = wp.zeros((steps, 1), dtype=wp.float64)

        def evaluate(x, target, gradient=False):
            values = [np.exp(x[0])] if fluid else [2.0, 0.0, np.exp(x[0])]
            p = wp.array(values, dtype=wp.float64, requires_grad=gradient)
            loss = wp.zeros(1, dtype=wp.float64, requires_grad=gradient)
            tape = wp.Tape() if gradient else None

            def step(i, state, local):
                out = wp.empty_like(state[0], requires_grad=local is not None)
                if fluid:
                    wp.launch(
                        flow.predict_viscosity,
                        out.shape,
                        inputs=[state[0], p, dt, 0, 1],
                        outputs=[out],
                    )
                else:
                    wp.launch(
                        structure.advance_material,
                        1,
                        inputs=[state[0], forces, i, p, dt],
                        outputs=[out],
                    )
                return (out,)

            state = (start,)
            if gradient and interval is not None:
                state = checkpointed(
                    step, state, steps, interval=interval, tape=tape, parameters=[p]
                )
            else:
                with tape or nullcontext():
                    for i in range(steps):
                        state = step(i, state, tape)
            with tape or nullcontext():
                wp.launch(
                    shear_error if fluid else spring_error,
                    1,
                    inputs=[*state, target],
                    outputs=[loss],
                )
            value = float(loss.numpy()[0])
            if not gradient:
                return value
            tape.backward(loss=loss)
            return value, np.exp(x) * p.grad.numpy()[-1]

        fit = minimize(
            evaluate, target, [truth * 1.6], [truth * 0.4], [truth * 2.5], 14
        )
        return dict(
            parameter="viscosity" if fluid else "stiffness",
            truth=truth,
            discrete=float(expected),
            steps=steps,
            **fit,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("warp", "fft"), default="warp")
    parser.add_argument(
        "--interval",
        type=int,
        help="Recompute blocks of this many steps during backward",
    )
    parser.add_argument(
        "--case", choices=("coupled", "fluid", "solid", "inlet"), default="coupled"
    )
    args = parser.parse_args()
    result = (
        identify(
            args.device,
            args.backend,
            iterations=24 if args.case == "inlet" else 14,
            interval=args.interval,
            fit_inlet=args.case == "inlet",
        )
        if args.case in ("coupled", "inlet")
        else analytic_inverse(args.case, args.device, args.interval)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
