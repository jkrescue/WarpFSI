# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diffuse immersed boundaries on signed-distance fields."""

import warp as wp


@wp.func
def solid_fraction(distance: wp.float64, half_width: wp.float64):
    """Smooth solid indicator for a negative-inside SDF and positive interface half-width.

    The indicator is one inside -half_width, one half at zero and zero
    outside half_width. Both arguments must use the same length units.
    """
    t = wp.clamp(wp.float64(0.5) * (wp.float64(1.0) - distance / half_width), wp.float64(0.0), wp.float64(1.0))
    return t * t * (wp.float64(3.0) - wp.float64(2.0) * t)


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
    mask = wp.vec3d(
        solid_fraction(d[0], half_width), solid_fraction(d[1], half_width), solid_fraction(d[2], half_width)
    )
    out[i, j, k] = v + wp.cw_mul(mask, wall[i, j, k] - v)
