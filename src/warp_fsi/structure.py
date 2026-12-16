"""Midpoint dynamics with one (coordinate, rate) pair per degree of freedom."""

import warp as wp

__all__ = [
    "advance_rigid",
    "react_rigid",
    "feedback_rigid",
    "advance",
    "react",
    "advance_xy",
    "react_xy",
    "feedback_xy",
    "midpoint",
    "apply_impulse",
    "move",
    "feedback",
    "displacement_cost",
]

real = wp.float64
Body = wp.array(dtype=wp.vec2d)
Vector = wp.array(dtype=real)


@wp.func
def apply_impulse(
    state: wp.vec2d, impulse: real, mass: real, damping: real, stiffness: real, dt: real
):
    h = dt * real(0.5)
    dv = impulse / (mass + h * damping + h * h * stiffness)
    return state + wp.vec2d(h * dv, dv)


@wp.func
def midpoint(state: wp.vec2d, force: real, m: real, c: real, k: real, dt: real):
    h = dt * real(0.5)
    y, v = state[0], state[1]
    mid = (m * v + h * (force - k * y)) / (m + h * c + h * h * k)
    return wp.vec2d(y + dt * mid, real(2.0) * mid - v)


@wp.kernel
def react_xy(
    q: Body,
    impulse: Vector,
    mass: real,
    damping: real,
    stiffness: real,
    dt: real,
    out: Body,
):
    axis = wp.tid()
    out[axis] = apply_impulse(q[axis], impulse[axis], mass, damping, stiffness, dt)


@wp.kernel
def advance_xy(
    q: Body,
    actions: wp.array(dtype=wp.vec2d),
    index: int,
    m: real,
    c: real,
    k: real,
    dt: real,
    out: Body,
):
    """One force pair per time step. Both axes use the same support parameters."""
    axis = wp.tid()
    out[axis] = midpoint(q[axis], actions[index][axis], m, c, k, dt)


@wp.kernel
def feedback_xy(
    q: Body,
    gains: wp.array(dtype=wp.vec2d),
    index: int,
    force: wp.array(dtype=wp.vec2d),
):
    """Launch dim=1. One bounded force per component."""
    force[0] = wp.vec2d(
        -wp.tanh(gains[index][0] * q[0][1]), -wp.tanh(gains[index][1] * q[1][1])
    )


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
    out[0] = apply_impulse(q[0], impulse[1], mass, damping, stiffness, dt)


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
    out[0] = midpoint(q[0], actions[index], m, c, k, dt)


@wp.kernel
def displacement_cost(
    q: wp.array(dtype=wp.vec2d), dt: wp.float64, cost: wp.array(dtype=wp.float64)
):
    axis = wp.tid()
    wp.atomic_add(cost, 0, dt * q[axis][0] * q[axis][0])


@wp.kernel
def feedback(q: Body, gains: Vector, i: int, force: Vector):
    """Smooth, unit-bounded damping force evaluated at the current state."""
    force[0] = -wp.tanh(gains[i] * q[0][1])


@wp.kernel
def advance_rigid(
    q: Body,
    actions: wp.array(dtype=wp.vec3d),
    index: int,
    m: wp.vec3d,
    c: wp.vec3d,
    k: wp.vec3d,
    dt: real,
    out: Body,
):
    """Launch three threads for x, y and angle in radians."""
    i = wp.tid()
    out[i] = midpoint(q[i], actions[index][i], m[i], c[i], k[i], dt)


@wp.kernel
def react_rigid(
    q: Body, impulse: Vector, m: wp.vec3d, c: wp.vec3d, k: wp.vec3d, dt: real, out: Body
):
    i = wp.tid()
    out[i] = apply_impulse(q[i], impulse[i], m[i], c[i], k[i], dt)


@wp.kernel
def feedback_rigid(
    q: Body,
    gains: wp.array(dtype=wp.vec3d),
    index: int,
    force: wp.array(dtype=wp.vec3d),
):
    """Launch one thread for a bounded force and torque command."""
    g = gains[index]
    force[0] = wp.vec3d(
        -wp.tanh(g[0] * q[0][1]), -wp.tanh(g[1] * q[1][1]), -wp.tanh(g[2] * q[2][1])
    )
