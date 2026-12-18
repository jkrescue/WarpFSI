# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diffuse immersed boundaries on signed-distance fields."""

import warp as wp


@wp.func
def solid_fraction(distance: wp.float64, half_width: wp.float64):
    """Smooth solid indicator for a negative-inside SDF and positive interface half-width.

    The indicator is one inside -half_width, one half at zero and zero
    outside half_width. Both arguments must use the same length units.
    Nonfinite inputs and nonpositive half-widths return NaN.
    """
    if not wp.isfinite(distance) or not wp.isfinite(half_width) or half_width <= wp.float64(0.0):
        return wp.float64(wp.nan)
    t = wp.clamp(wp.float64(0.5) * (wp.float64(1.0) - distance / half_width), wp.float64(0.0), wp.float64(1.0))
    return t * t * (wp.float64(3.0) - wp.float64(2.0) * t)


@wp.func
def _mask(d: wp.vec3d, half_width: wp.float64):
    return wp.vec3d(
        solid_fraction(d[0], half_width), solid_fraction(d[1], half_width), solid_fraction(d[2], half_width)
    )


@wp.kernel
def penalize_mac3d(
    velocity: wp.array3d[wp.vec3d],
    distance: wp.array3d[wp.vec3d],
    wall: wp.array3d[wp.vec3d],
    half_width: wp.float64,
    out: wp.array3d[wp.vec3d],
):
    """Relax face velocities toward the prescribed wall using a smooth solid mask.

    Launch over the common (nx, ny, nz) shape. Vector component k holds
    the value on the lower face normal to axis k, including the SDF sampled
    at that face. Supply a positive half_width in SDF units and a distinct
    output. This is one explicit correction, before pressure projection.
    """
    i, j, k = wp.tid()
    v = velocity[i, j, k]
    d = distance[i, j, k]
    out[i, j, k] = v + wp.cw_mul(_mask(d, half_width), wall[i, j, k] - v)


@wp.kernel
def accumulate_modal_moments_mac3d(
    velocity: wp.array3d[wp.vec3d],
    distance: wp.array3d[wp.vec3d],
    mode: wp.array3d[wp.vec3d],
    half_width: wp.float64,
    moments: wp.array[wp.float64],
):
    """Accumulate fluid momentum and inertia for one prescribed wall mode.

    Launch over (nx, ny). Each thread sums a column of lower-face values.
    Supply the face velocity b for unit generalized speed, negative-inside
    distances and a positive mask half-width as in penalize_mac3d. Zero the
    two-element output before use. At unit face mass the entries are
    sum(mask*b*u) and sum(mask*b*b). Scale both by the uniform face mass
    for dimensional calculations. For rotation b is the signed moment arm.
    """
    i, j = wp.tid()
    momentum = wp.float64(0.0)
    inertia = wp.float64(0.0)
    for k in range(velocity.shape[2]):
        d = distance[i, j, k]
        b = mode[i, j, k]
        weighted = wp.cw_mul(b, _mask(d, half_width))
        momentum += wp.dot(weighted, velocity[i, j, k])
        inertia += wp.dot(weighted, b)
    wp.atomic_add(moments, 0, momentum)
    wp.atomic_add(moments, 1, inertia)
