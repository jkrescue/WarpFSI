# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immersed boundary transfers on a two-dimensional staggered grid."""

import math
from typing import Literal

import warp as wp
from warp._src.context import register_api_function

_Field = wp.array3d[wp.float64]
_Points = wp.array2d[wp.float64]


@wp.struct
class Grid2D:
    """Physical origin and positive face spacing. Construct with :func:`warp.ibm.make_grid_2d`."""

    origin: wp.vec2d
    spacing: wp.vec2d


def make_grid_2d(*, origin: tuple[float, float] = (0.0, 0.0), spacing: tuple[float, float] = (1.0, 1.0)) -> Grid2D:
    """Create a staggered grid descriptor for immersed boundary transfers.

    Args:
        origin: Physical position of the lower left cell corner.
        spacing: Physical cell widths along x and y.

    Raises:
        ValueError: If the coordinates are invalid or spacing is nonpositive.

    Example:
        >>> import warp as wp
        >>> import warp.ibm
        >>> grid = wp.ibm.make_grid_2d(spacing=(0.5, 2.0))
        >>> float(grid.spacing[0])
        0.5
    """
    if len(origin) != 2 or not all(math.isfinite(v) for v in origin):
        raise ValueError("Expected two finite origin coordinates")
    if len(spacing) != 2 or not all(math.isfinite(v) and v > 0 for v in spacing):
        raise ValueError("Expected two positive finite grid spacings")
    grid = Grid2D()
    grid.origin = wp.vec2d(*origin)
    grid.spacing = wp.vec2d(*spacing)
    return grid


@wp.func
def linear_weight(x: wp.float64, i: int):
    """Compact linear basis at node i in dimensionless index coordinates."""
    return wp.max(wp.float64(0.0), wp.float64(1.0) - wp.abs(x - wp.float64(i)))


@wp.func
def mac_index(grid: Grid2D, k: int, x: wp.float64, y: wp.float64):
    """Physical marker position to index coordinates on face component k."""
    return wp.vec2d(
        (x - grid.origin[0]) / grid.spacing[0] - wp.float64(k) * wp.float64(0.5),
        (y - grid.origin[1]) / grid.spacing[1] - wp.float64(1 - k) * wp.float64(0.5),
    )


@wp.func
def valid_stencil(u: _Field, k: int, x: wp.float64, y: wp.float64):
    """Require both x neighbors. Bound y before converting to a Warp int32."""
    return (
        k >= 0
        and k < u.shape[0]
        and u.shape[2] > 0
        and x >= wp.float64(0.0)
        and x < wp.float64(u.shape[1] - 1)
        and wp.abs(y) < wp.float64(2147483646.0)
    )


@wp.func
def sample_linear_periodic_y(u: _Field, k: int, x: wp.float64, y: wp.float64):
    """Bilinear gather in component index coordinates. Invalid inputs yield NaN."""
    if not valid_stencil(u, k, x, y):
        return wp.float64(wp.nan)
    i, j = int(wp.floor(x)), int(wp.floor(y))
    n = u.shape[2]
    value = wp.float64(0.0)
    for a in range(2):
        for b in range(2):
            w = linear_weight(x, i + a) * linear_weight(y, j + b)
            value += w * u[k, i + a, ((j + b) % n + n) % n]
    return value


@wp.func
def spread_add_linear_periodic_y(out: _Field, k: int, x: wp.float64, y: wp.float64, value: wp.float64):
    """Atomic transpose gather. Return False without writing on invalid input."""
    if not valid_stencil(out, k, x, y):
        return False
    i, j = int(wp.floor(x)), int(wp.floor(y))
    n = out.shape[2]
    for a in range(2):
        for b in range(2):
            w = linear_weight(x, i + a) * linear_weight(y, j + b)
            wp.atomic_add(out, k, i + a, ((j + b) % n + n) % n, w * value)
    return True


@wp.func_replay(spread_add_linear_periodic_y)
def _replay_spread(out: _Field, k: int, x: wp.float64, y: wp.float64, value: wp.float64):
    # Warp re-evaluates a function's return value during reverse mode.
    # Reproduce the validity predicate without applying atomic updates twice.
    return valid_stencil(out, k, x, y)


@wp.func
def cubic_weight(x: wp.float64, i: int):
    """Cardinal Catmull-Rom basis, C1 with signed outer lobes."""
    r = wp.abs(x - wp.float64(i))
    if r < wp.float64(1.0):
        return wp.float64(1.0) + r * r * (wp.float64(1.5) * r - wp.float64(2.5))
    if r < wp.float64(2.0):
        t = wp.float64(2.0) - r
        return wp.float64(0.5) * (wp.float64(1.0) - r) * t * t
    return wp.float64(0.0)


@wp.func
def valid_four_point_stencil(u: _Field, k: int, x: wp.float64, y: wp.float64):
    return valid_stencil(u, k, x, y) and x >= wp.float64(1.0) and x < wp.float64(u.shape[1] - 2) and u.shape[2] >= 4


@wp.func
def peskin4_weight(x: wp.float64, i: int):
    """Peskin's four-point regularized delta in index units (Acta Numerica, 2002)."""
    r = wp.abs(x - wp.float64(i))
    one = wp.float64(1.0)
    if r < one:
        return (wp.float64(3.0) - wp.float64(2.0) * r + wp.sqrt(one + wp.float64(4.0) * r * (one - r))) / wp.float64(
            8.0
        )
    if r < wp.float64(2.0):
        # Rationalize the outer branch to avoid cancellation near the edge.
        t = wp.float64(2.0) - r
        return t * t / (one + wp.float64(2.0) * t + wp.sqrt(one + wp.float64(4.0) * t * (one - t)))
    return wp.float64(0.0)


def _four_point_transfer(weight):
    @wp.func
    def sample(u: _Field, k: int, x: wp.float64, y: wp.float64):
        """Four-point gather in component index coordinates. Invalid inputs yield NaN."""
        if not valid_four_point_stencil(u, k, x, y):
            return wp.float64(wp.nan)
        i, j = int(wp.floor(x)) - 1, int(wp.floor(y)) - 1
        n = u.shape[2]
        value = wp.float64(0.0)
        for a in range(4):
            for b in range(4):
                w = weight(x, i + a) * weight(y, j + b)
                value += w * u[k, i + a, ((j + b) % n + n) % n]
        return value

    @wp.func
    def spread(out: _Field, k: int, x: wp.float64, y: wp.float64, value: wp.float64):
        """Atomic transpose gather. Return False without writing on invalid input."""
        if not valid_four_point_stencil(out, k, x, y):
            return False
        i, j = int(wp.floor(x)) - 1, int(wp.floor(y)) - 1
        n = out.shape[2]
        for a in range(4):
            for b in range(4):
                w = weight(x, i + a) * weight(y, j + b)
                wp.atomic_add(out, k, i + a, ((j + b) % n + n) % n, w * value)
        return True

    @wp.func_replay(spread)
    def _replay(out: _Field, k: int, x: wp.float64, y: wp.float64, value: wp.float64):
        # Warp re-evaluates a function's return value during reverse mode.
        # Reproduce the validity predicate without applying atomic updates twice.
        return valid_four_point_stencil(out, k, x, y)

    return sample, spread


_sample_cubic, _spread_cubic = _four_point_transfer(cubic_weight)
_sample_peskin4, _spread_peskin4 = _four_point_transfer(peskin4_weight)


@wp.func
def sample_cubic_periodic_y(u: _Field, k: int, x: wp.float64, y: wp.float64):
    """Catmull-Rom gather in component index coordinates. Invalid inputs yield NaN."""
    return _sample_cubic(u, k, x, y)


@wp.func
def spread_add_cubic_periodic_y(out: _Field, k: int, x: wp.float64, y: wp.float64, value: wp.float64):
    """Atomic transpose of Catmull-Rom gather. Invalid inputs return False without writing."""
    return _spread_cubic(out, k, x, y, value)


@wp.func_replay(spread_add_cubic_periodic_y)
def _replay_cubic(out: _Field, k: int, x: wp.float64, y: wp.float64, value: wp.float64):
    # The public wrapper also needs a side-effect-free replay.
    return valid_four_point_stencil(out, k, x, y)


@wp.kernel
def compute_direct_forcing(sampled: _Points, target: _Points, gain: wp.array[wp.float64], impulse: _Points):
    """One explicit correction per marker component, positive toward the fluid.

    gain contains one shared coefficient or one per marker, including any
    quadrature and mass factors. The caller handles projection and iteration.
    """
    m, k = wp.tid()
    if gain.shape[0] != 1 and gain.shape[0] != sampled.shape[0]:
        impulse[m, k] = wp.float64(wp.nan)
        return
    index = m
    if gain.shape[0] == 1:
        index = 0
    impulse[m, k] = gain[index] * (target[m, k] - sampled[m, k])


def _transfer_kernels(sample, spread):
    # Specialize once at import. Gather and its transpose share a stencil.
    @wp.kernel
    def gather_mac2d(u: _Field, points: _Points, grid: Grid2D, sampled: _Points):
        """Launch (count, 2). Overwrite sampled velocities at physical positions."""
        m, k = wp.tid()
        xy = mac_index(grid, k, points[m, 0], points[m, 1])
        sampled[m, k] = sample(u, k, xy[0], xy[1])

    @wp.kernel
    def scatter_add_mac2d(
        points: _Points,
        values: _Points,
        grid: Grid2D,
        delta: _Field,
        valid: wp.array2d[wp.int32],
    ):
        """Launch (count, 2). Accumulate values and overwrite per-component validity."""
        m, k = wp.tid()
        xy = mac_index(grid, k, points[m, 0], points[m, 1])
        ok = spread(delta, k, xy[0], xy[1], values[m, k])
        valid[m, k] = int(ok)

    @wp.func
    def wall(
        u: _Field,
        markers: _Points,
        old: wp.array[wp.vec2d],
        q: wp.array[wp.vec2d],
        dt: wp.float64,
        m: int,
        k: int,
        ndof: int,
    ):
        # Predicted geometry stays fixed during the correction iterations.
        x = markers[m, 0]
        y = markers[m, 1]
        lever = wp.float64(0.0)
        target = wp.float64(0.0)
        if ndof == 1:
            y = y + old[0][0] + dt * old[0][1]
            target = wp.float64(k) * q[0][1]
        else:
            x = x + old[0][0] + dt * old[0][1]
            y = y + old[1][0] + dt * old[1][1]
            target = q[k][1]
            if ndof == 3:
                rx = markers[m, 0] - wp.float64(u.shape[1]) * wp.float64(0.5)
                ry = markers[m, 1] - wp.float64(u.shape[2]) * wp.float64(0.5)
                lever = wp.vec2d(-ry, rx)[k]
        x -= wp.float64(k) * wp.float64(0.5)
        y -= wp.float64(1 - k) * wp.float64(0.5)
        error = sample(u, k, x, y) - target
        if ndof == 3:
            error -= lever * q[2][1]
        return wp.vec4d(x, y, error, lever)

    @wp.kernel
    def coupled_correction(
        u: _Field,
        markers: _Points,
        old: wp.array[wp.vec2d],
        q: wp.array[wp.vec2d],
        dt: wp.float64,
        gain: wp.array[wp.float64],
        delta: _Field,
        impulse: wp.array[wp.float64],
        slip: _Points,
    ):
        """Use a shared gain or per-marker gains. State rows select y, xy or xy plus rotation."""
        m, k = wp.tid()
        w = wall(u, markers, old, q, dt, m, k, q.shape[0])
        slip[m, k] = w[2]
        change = -gain[wp.min(m, gain.shape[0] - 1)] * w[2]
        wp.atomic_add(impulse, k, -change)
        if q.shape[0] == 3:
            wp.atomic_add(impulse, 2, -change * w[3])
        spread(delta, k, w[0], w[1], change)

    return gather_mac2d, scatter_add_mac2d, coupled_correction


gather_mac2d, scatter_add_mac2d, coupled_correction = _transfer_kernels(
    sample_linear_periodic_y, spread_add_linear_periodic_y
)
gather_mac2d_cubic, scatter_add_mac2d_cubic, coupled_correction_cubic = _transfer_kernels(
    sample_cubic_periodic_y, spread_add_cubic_periodic_y
)
_Basis = Literal["linear", "catmull_rom", "peskin4"]
_TRANSFERS = {
    "linear": (gather_mac2d, scatter_add_mac2d, coupled_correction),
    "catmull_rom": (gather_mac2d_cubic, scatter_add_mac2d_cubic, coupled_correction_cubic),
    "peskin4": _transfer_kernels(_sample_peskin4, _spread_peskin4),
}


def _select_transfer(basis: _Basis):
    if not isinstance(basis, str) or basis not in _TRANSFERS:
        raise ValueError("Expected linear, catmull_rom or peskin4 for the transfer basis")
    return _TRANSFERS[basis]


def get_transfer_kernels(basis: _Basis):
    """Return a matched (gather, scatter_add) kernel pair for a 2D MAC grid.

    Select once on the host and launch both kernels over (marker_count, 2).
    Linear uses two nodes per axis. Both catmull_rom (cardinal interpolation)
    and peskin4 (regularized delta) use four. Stencils must fit in x and wrap
    periodically in y. Scatter is the unweighted transpose. Include quadrature
    and cell-volume factors in the supplied values as needed.
    """
    gather, scatter, _ = _select_transfer(basis)
    return gather, scatter


@wp.kernel
def transform_rigid_markers(
    local: _Points,
    pose: wp.array[wp.vec3d],
    twist: wp.array[wp.vec3d],
    points: _Points,
    target: _Points,
):
    """Launch count. Rotate body offsets, then apply planar translation and spin."""
    m = wp.tid()
    p, v = pose[0], twist[0]
    c, s = wp.cos(p[2]), wp.sin(p[2])
    x = c * local[m, 0] - s * local[m, 1]
    y = s * local[m, 0] + c * local[m, 1]
    points[m, 0] = p[0] + x
    points[m, 1] = p[1] + y
    target[m, 0] = v[0] - v[2] * y
    target[m, 1] = v[1] + v[2] * x


@wp.kernel
def accumulate_rigid_reaction(
    points: _Points,
    pose: wp.array[wp.vec3d],
    impulse: _Points,
    reaction: wp.array[wp.float64],
):
    """Launch count. Accumulate opposite linear and angular impulses about pose."""
    m = wp.tid()
    x = points[m, 0] - pose[0][0]
    y = points[m, 1] - pose[0][1]
    fx, fy = -impulse[m, 0], -impulse[m, 1]
    wp.atomic_add(reaction, 0, fx)
    wp.atomic_add(reaction, 1, fy)
    wp.atomic_add(reaction, 2, x * fy - y * fx)


@wp.kernel
def compute_slip_components(sampled: _Points, target: _Points, normals: _Points, out: _Points):
    """Launch count. Resolve fluid minus wall velocity along n and (-ny, nx).

    Supply unit normals at the sampling points. The signed components have
    velocity units and may enter a loss directly.
    """
    m = wp.tid()
    x = sampled[m, 0] - target[m, 0]
    y = sampled[m, 1] - target[m, 1]
    nx, ny = normals[m, 0], normals[m, 1]
    out[m, 0] = nx * x + ny * y
    out[m, 1] = nx * y - ny * x


@wp.kernel
def sample_ellipse_markers(
    center: wp.vec2d,
    axes: wp.array[wp.float64],
    markers: _Points,
    weights: wp.array[wp.float64],
):
    """Sample an axis-aligned ellipse at fixed angles. weights are arc lengths."""
    i = wp.tid()
    da = wp.float64(2.0) * wp.float64(wp.pi) / wp.float64(markers.shape[0])
    angle = wp.float64(i) * da
    c, s = wp.cos(angle), wp.sin(angle)
    a, b = axes[0], axes[1]
    markers[i, 0] = center[0] + a * c
    markers[i, 1] = center[1] + b * s
    weights[i] = da * wp.sqrt(a * a * s * s + b * b * c * c)


register_api_function(mac_index, module="warp.ibm", differentiable=True)
register_api_function(sample_linear_periodic_y, module="warp.ibm", differentiable=True)
register_api_function(spread_add_linear_periodic_y, module="warp.ibm", differentiable=True)
register_api_function(sample_cubic_periodic_y, module="warp.ibm", differentiable=True)
register_api_function(spread_add_cubic_periodic_y, module="warp.ibm", differentiable=True)
