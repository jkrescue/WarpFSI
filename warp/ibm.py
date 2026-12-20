# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immersed boundary operators for staggered grids.

Import this module explicitly with ``import warp.ibm``. For 2D markers, use the same grid for interpolation and spreading.
For unit cell widths,
the two velocity components are offset by (0, 0.5) and (0.5, 0).
A constant velocity of one and a stationary marker give an impulse
of -0.5 per component for a gain of 0.5.

Example:
    >>> import warp as wp
    >>> import warp.ibm
    >>> grid = wp.ibm.make_grid_2d()
    >>> u = wp.ones((2, 8, 8), dtype=wp.float64)
    >>> x = wp.array([[3.25, 4.75]], dtype=wp.float64)
    >>> velocity = wp.empty_like(x)
    >>> wall = wp.zeros_like(x)
    >>> gain = wp.array([0.5], dtype=wp.float64)
    >>> impulse = wp.empty_like(x)
    >>> delta = wp.zeros_like(u)
    >>> valid = wp.empty(x.shape, dtype=wp.int32)
    >>> wp.launch(wp.ibm.gather_mac2d, x.shape, inputs=[u, x, grid], outputs=[velocity])
    >>> wp.launch(wp.ibm.compute_direct_forcing, x.shape, inputs=[velocity, wall, gain], outputs=[impulse])
    >>> wp.launch(wp.ibm.scatter_add_mac2d, x.shape, inputs=[x, impulse, grid], outputs=[delta, valid])
    >>> delta.numpy().sum().item()
    -1.0

For 3D volume penalization, each cell stores three lower-face samples in a
``wp.vec3d``. Compute the signed distance at each face, negative inside the
solid. Launch ``penalize_mac3d`` before the pressure projection.

Example:
    >>> import warp as wp
    >>> import warp.ibm
    >>> shape = (2, 2, 2)
    >>> u = wp.ones(shape, dtype=wp.vec3d)
    >>> wall = wp.zeros_like(u)
    >>> distance = wp.full(shape, value=wp.vec3d(-1.0, 0.0, 1.0), dtype=wp.vec3d)
    >>> out = wp.empty_like(u)
    >>> wp.launch(wp.ibm.penalize_mac3d, shape, inputs=[u, distance, wall, 1.0], outputs=[out])
    >>> out.numpy()[0, 0, 0].tolist()
    [0.0, 0.5, 1.0]
"""

from warp._src.ibm.flow import add_velocity_increment as add_velocity_increment
from warp._src.ibm.flow import predict_velocity as predict_velocity
from warp._src.ibm.projection import PressureProjector as PressureProjector
from warp._src.ibm.replay import integrate_checkpointed as integrate_checkpointed
from warp._src.ibm.step import advance_coupled as advance_coupled
from warp._src.ibm.structure import compute_coupling_gain as compute_coupling_gain
from warp._src.ibm.structure import compute_marker_gains as compute_marker_gains
from warp._src.ibm.transfer import Grid2D as Grid2D
from warp._src.ibm.transfer import accumulate_rigid_reaction as accumulate_rigid_reaction
from warp._src.ibm.transfer import compute_direct_forcing as compute_direct_forcing
from warp._src.ibm.transfer import compute_slip_components as compute_slip_components
from warp._src.ibm.transfer import gather_mac2d as gather_mac2d
from warp._src.ibm.transfer import gather_mac2d_cubic as gather_mac2d_cubic
from warp._src.ibm.transfer import get_transfer_kernels as get_transfer_kernels
from warp._src.ibm.transfer import mac_index as mac_index
from warp._src.ibm.transfer import make_grid_2d as make_grid_2d
from warp._src.ibm.transfer import sample_cubic_periodic_y as sample_cubic_periodic_y
from warp._src.ibm.transfer import sample_ellipse_markers as sample_ellipse_markers
from warp._src.ibm.transfer import sample_linear_periodic_y as sample_linear_periodic_y
from warp._src.ibm.transfer import scatter_add_mac2d as scatter_add_mac2d
from warp._src.ibm.transfer import scatter_add_mac2d_cubic as scatter_add_mac2d_cubic
from warp._src.ibm.transfer import spread_add_cubic_periodic_y as spread_add_cubic_periodic_y
from warp._src.ibm.transfer import spread_add_linear_periodic_y as spread_add_linear_periodic_y
from warp._src.ibm.transfer import transform_rigid_markers as transform_rigid_markers
from warp._src.ibm.volume import accumulate_modal_moments_mac3d as accumulate_modal_moments_mac3d
from warp._src.ibm.volume import penalize_mac3d as penalize_mac3d
from warp._src.ibm.volume import solid_fraction as solid_fraction
