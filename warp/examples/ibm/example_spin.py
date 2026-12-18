# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Infer a spinning sphere's equatorial speed from an exterior fluid measurement."""

import argparse
from contextlib import nullcontext

import numpy as np

import warp as wp
from warp.examples.ibm._volume import Field, PeriodicFlow, face, real


@wp.kernel
def sphere(speed: wp.array[real], distance: Field, wall: Field):
    i, j, k = wp.tid()
    n = distance.shape[0]
    radius = real(n) / real(5.0)
    d = wp.vec3d()
    velocity = wp.vec3d()
    for c in range(3):
        x = face(i, j, k, c, n)
        d[c] = wp.length(x) - radius
        tangent = wp.vec3d(-x[1], x[0], real(0.0))
        velocity[c] = speed[0] * tangent[c] / radius
    distance[i, j, k] = d
    wall[i, j, k] = velocity


@wp.kernel
def probe(u: Field, observation: wp.array[real]):
    # Average tangential speed in the equatorial plane just outside the mask.
    p = wp.tid()
    n = u.shape[0]
    m = n // 2
    r = m + n // 5 + 2
    k = m - 1 + p
    value = u[r, m, k][1] - u[n - r - 1, m, k][1] + u[m, n - r - 1, k][0] - u[m, r, k][0]
    wp.atomic_add(observation, 0, value / real(8.0))


def measure(speed, *, n=32, steps=16, gradient=False):
    """Return the scalar probe, its optional derivative and the final face field."""
    if n < 20 or n % 2 or steps < 1 or not np.isfinite(speed) or abs(speed) > 0.15:
        raise ValueError("Use even n >= 20, positive steps and |speed| <= 0.15")
    flow = PeriodicFlow(n)
    parameter = wp.array([speed], dtype=real, requires_grad=gradient)
    distance = wp.empty(flow.shape, dtype=wp.vec3d)
    wall = wp.empty_like(distance, requires_grad=gradient)
    u = wp.zeros_like(distance, requires_grad=gradient)
    observation = wp.zeros(1, dtype=real, requires_grad=gradient)
    tape = wp.Tape() if gradient else None
    with tape if gradient else nullcontext():
        wp.launch(sphere, flow.shape, inputs=[parameter], outputs=[distance, wall])
        for _ in range(steps):
            u = flow.step(u, 0.08, distance, wall, 2, tape)
        wp.launch(probe, 2, inputs=[u], outputs=[observation])
    derivative = None
    if gradient:
        tape.backward(loss=observation)
        derivative = parameter.grad.numpy()[0]
    value, field = observation.numpy()[0], u.numpy()
    if not np.isfinite(field).all() or not np.isfinite(value) or (gradient and not np.isfinite(derivative)):
        raise FloatingPointError("Nonfinite sphere trajectory or sensitivity")
    return value, derivative, field


def identify(target, initial=0.04, iterations=4):
    """Bounded Newton iteration for one synthetic speed observation."""
    if not np.isfinite(target) or type(iterations) is not int or iterations < 1:
        raise ValueError("Expected a finite observation and positive iteration count")
    speed = initial
    history = []
    for _ in range(iterations):
        value, slope, _ = measure(speed, gradient=True)
        history.append((speed, value, slope))
        if abs(value - target) < 1.0e-11:
            return np.asarray(history)
        if not np.isfinite(slope) or abs(slope) < 1.0e-10:
            raise ArithmeticError("Probe is insensitive to the rotation")
        speed = np.clip(speed - (value - target) / slope, -0.15, 0.15)
    raise RuntimeError("No bounded speed reached the requested observation within the iteration limit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with wp.ScopedDevice(args.device):
        print(identify(measure(0.08)[0]))
