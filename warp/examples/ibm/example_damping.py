# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open-loop vibration control of a spring-mounted disk with translation and spin."""

import argparse
from contextlib import nullcontext
from typing import NamedTuple

import numpy as np

import warp as wp
import warp.ibm

RADIUS = 4.0
DT = 0.5
STEPS = 96
COUNT = 36
MASS = np.pi * RADIUS**2
SUPPORT = (MASS, 0.2, 0.6, MASS * RADIUS**2 / 2, 2.0, 5.0)


@wp.kernel
def actuator(control: wp.array2d[wp.float64], radius: wp.float64, forces: wp.array2d[wp.float64]):
    i = wp.tid()
    forces[i, 0] = wp.float64(0.0)
    forces[i, 1] = control[i, 0]
    forces[i, 2] = radius * control[i, 1]


@wp.kernel
def running_cost(
    body: wp.array[wp.vec2d],
    control: wp.array2d[wp.float64],
    i: int,
    radius: wp.float64,
    dt: wp.float64,
    loss: wp.array[wp.float64],
):
    y = body[1][0]
    arc = radius * body[2][0]
    force, couple = control[i, 0], control[i, 1]
    effort = force * force + couple * couple
    wp.atomic_add(loss, 0, dt * (y * y + arc * arc + wp.float64(0.2) * effort))


class Response(NamedTuple):
    cost: float
    states: list[wp.array]
    velocity: wp.array
    gradient: np.ndarray | None

    @property
    def positions(self):
        """Post-step x, y and angle for plotting."""
        return np.stack([q.numpy()[:, 0] for q in self.states[1:]])


def simulate(plan, control, *, gradient=False, coupled=True, dt=DT, corrections=24):
    """Return a disk trajectory and final flow. Zero IBM gain isolates the support dynamics."""
    control = np.asarray(control, dtype=np.float64)
    if control.ndim != 2 or control.shape[1] != 2 or not len(control) or not np.isfinite(control).all():
        raise ValueError("Expected finite (steps, 2) controls")
    if not plan.inlet:
        raise ValueError("The disk experiment requires an inlet")
    n = plan.n
    angle = np.arange(COUNT) * (2 * np.pi / COUNT)
    field = np.zeros((2, n, n))
    field[0] = 0.1
    with wp.ScopedDevice(plan.device):
        u = wp.array(field, dtype=wp.float64)
        q = wp.array([[0.0, 0.0], [0.3, 0.0], [0.08, 0.0]], dtype=wp.vec2d)
        material = wp.array(SUPPORT, dtype=wp.float64)
        nu = wp.array([0.02], dtype=wp.float64)
        speed = wp.array([0.1], dtype=wp.float64)
        markers = wp.array(n / 2 + RADIUS * np.column_stack((np.cos(angle), np.sin(angle))), dtype=wp.float64)
        gain = wp.empty(1, dtype=wp.float64)
        wp.launch(wp.ibm.compute_coupling_gain, 1, [material, dt, RADIUS, len(angle)], [gain])
        if not coupled:
            gain.zero_()
        actions = wp.array(control, dtype=wp.float64, requires_grad=gradient)
        forces = wp.empty((len(control), 3), dtype=wp.float64, requires_grad=gradient)
        loss = wp.zeros(1, dtype=wp.float64, requires_grad=gradient)
        history = [q]
        tape = wp.Tape() if gradient else None
        with tape or nullcontext():
            wp.launch(actuator, len(control), [actions, RADIUS], [forces])
            for i in range(len(control)):
                u, q = wp.ibm.advance_coupled(
                    plan,
                    u,
                    q,
                    markers,
                    forces,
                    i,
                    material,
                    nu,
                    gain,
                    dt,
                    tape=tape,
                    inlet_speed=speed,
                    iters=corrections,
                )
                history.append(q)
                wp.launch(running_cost, 1, [q, actions, i, RADIUS, dt], [loss])
        if gradient:
            tape.backward(loss=loss)
        return Response(loss.numpy().item(), history, u, actions.grad.numpy().copy() if gradient else None)


def optimize(plan, steps=STEPS, iterations=4):
    """Projected descent with a bound on force and torque divided by radius."""
    control = np.zeros((steps, 2))
    for _ in range(iterations):
        response = simulate(plan, control, gradient=True)
        grad = response.gradient
        if not np.isfinite(grad).all():
            raise FloatingPointError("Nonfinite control gradient")
        for scale in 0.5 ** np.arange(10):
            trial = np.clip(control - scale * grad, -0.25, 0.25)
            if simulate(plan, trial).cost < response.cost:
                control = trial
                break
        else:
            break
    return control


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    plan = wp.ibm.PressureProjector(48, inlet=True, device=args.device)
    control = optimize(plan)
    for name, inputs in (("Passive", np.zeros_like(control)), ("Controlled", control)):
        response = simulate(plan, inputs)
        print(name, "cost", response.cost, "RMS [x, y, angle]", np.sqrt(np.mean(response.positions**2, axis=0)))
