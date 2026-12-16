"""Transverse structural dynamics. Launch each kernel with dim=1."""

import warp as wp

__all__ = ["advance", "react", "move", "feedback", "displacement_cost"]

real = wp.float64
Body = wp.array(dtype=wp.vec2d)
Vector = wp.array(dtype=real)


@wp.kernel
def react(
    q: Body,
    impulse: Vector,
    mass: real,
    damping: real,
    stiffness: real,
    dt: real,
    out: Body,
):
    """Apply a body impulse to the midpoint prediction, including displacement."""
    h = dt * real(0.5)
    dv = impulse[1] / (mass + h * damping + h * h * stiffness)
    out[0] = q[0] + wp.vec2d(h * dv, dv)


@wp.kernel
def move(q: Body, actions: Vector, index: int, dt: real, out: Body):
    v = actions[index]
    out[0] = wp.vec2d(q[0][0] + dt * v, v)


@wp.kernel
def advance(
    q: wp.array(dtype=wp.vec2d),
    actions: wp.array(dtype=wp.float64),
    index: int,
    m: wp.float64,
    c: wp.float64,
    k: wp.float64,
    dt: wp.float64,
    out: wp.array(dtype=wp.vec2d),
):
    """Midpoint step for mass, damping, stiffness and indexed external force."""
    h = dt * real(0.5)
    y, v = q[0][0], q[0][1]
    mid = (m * v + h * (actions[index] - k * y)) / (m + h * c + h * h * k)
    out[0] = wp.vec2d(y + wp.float64(2.0) * h * mid, wp.float64(2.0) * mid - v)


@wp.kernel
def displacement_cost(
    q: wp.array(dtype=wp.vec2d), dt: wp.float64, cost: wp.array(dtype=wp.float64)
):
    wp.atomic_add(cost, 0, dt * q[0][0] * q[0][0])


@wp.kernel
def feedback(q: Body, gains: Vector, i: int, force: Vector):
    """Smooth, unit-bounded damping force evaluated at the current state."""
    force[0] = -wp.tanh(gains[i] * q[0][1])
