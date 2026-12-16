# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Midpoint dynamics with one (coordinate, rate) pair per degree of freedom."""

import warp as wp

real = wp.float64
Body = wp.array[wp.vec2d]
Vector = wp.array[real]


@wp.func
def apply_impulse(state: wp.vec2d, impulse: real, mass: real, damping: real, stiffness: real, dt: real):
    h = dt * real(0.5)
    dv = impulse / (mass + h * damping + h * h * stiffness)
    return state + wp.vec2d(h * dv, dv)


@wp.func
def midpoint(state: wp.vec2d, force: real, m: real, c: real, k: real, dt: real):
    h = dt * real(0.5)
    y, v = state[0], state[1]
    mid = (m * v + h * (force - k * y)) / (m + h * c + h * h * k)
    return wp.vec2d(y + dt * mid, real(2.0) * mid - v)


@wp.func
def _coefficients(material: Vector, axis: int):
    # Translations share one support. The third coordinate is the disk angle.
    start = 0
    if axis == 2:
        start = 3
    return wp.vec3d(material[start], material[start + 1], material[start + 2])


@wp.kernel
def advance_material(
    q: Body,
    force: wp.array2d[real],
    step: int,
    material: Vector,
    dt: real,
    out: Body,
):
    """One thread per coordinate. Material is [m,c,k] plus optional [I,c_theta,k_theta]."""
    axis = wp.tid()
    p = _coefficients(material, axis)
    out[axis] = midpoint(q[axis], force[step, axis], p[0], p[1], p[2], dt)


@wp.kernel
def react_material(q: Body, impulse: Vector, material: Vector, dt: real, out: Body):
    """Use the y impulse for a single transverse coordinate."""
    axis = wp.tid()
    p = _coefficients(material, axis)
    j = axis
    if q.shape[0] == 1:
        j = 1
    out[axis] = apply_impulse(q[axis], impulse[j], p[0], p[1], p[2], dt)


@wp.kernel
def compute_coupling_gain(material: Vector, dt: real, radius: real, count: int, gain: Vector):
    """Launch once per constant design. Differentiate the IBM relaxation too."""
    h = dt * real(0.5)
    denom = material[0] + h * material[1] + h * h * material[2]
    if material.shape[0] == 6:
        rotary = (material[3] + h * material[4] + h * h * material[5]) / (radius * radius)
        denom = wp.min(denom, rotary)
    length = real(2.0) * real(wp.pi) * radius
    gain[0] = (length / real(count)) / (real(1.0) + length / denom)


@wp.kernel
def _length(weights: Vector, total: Vector):
    wp.atomic_add(total, 0, weights[wp.tid()])


@wp.kernel
def _local_gains(material: Vector, dt: real, weights: Vector, total: Vector, gain: Vector):
    i = wp.tid()
    h = dt * real(0.5)
    denom = material[0] + h * material[1] + h * h * material[2]
    gain[i] = weights[i] * denom / (denom + total[0])


def compute_marker_gains(material, dt, weights):
    """Arc-weighted IBM relaxation for a translating body. Call inside the tape."""
    if (
        material.shape != (3,)
        or material.dtype != real
        or weights.dtype != real
        or weights.ndim != 1
        or not weights.size
        or material.device != weights.device
    ):
        raise ValueError("Expected [mass,damping,stiffness] and nonempty arc weights on one device")
    grad = material.requires_grad or weights.requires_grad
    with wp.ScopedDevice(material.device):
        total = wp.zeros(1, dtype=real, requires_grad=grad)
        gain = wp.empty_like(weights, requires_grad=grad)
        wp.launch(_length, weights.size, inputs=[weights], outputs=[total])
        wp.launch(
            _local_gains,
            weights.size,
            inputs=[material, dt, weights, total],
            outputs=[gain],
        )
        return gain
