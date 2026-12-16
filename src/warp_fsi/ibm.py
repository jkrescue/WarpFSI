"""Warp device functions and launchable 2D immersed-boundary transfer operators.

Fields are float64 (2, nx, ny), markers are float64 (count, 2).
Only y is periodic. Marker values are already integrated; spreading adds
the transpose of interpolation, without time, mass or quadrature factors.
"""

import math

import warp as wp

__all__ = [
    "Grid2D",
    "grid2d",
    "ellipse_markers",
    "transverse_correction",
    "disk_correction",
    "disk_correction_cubic",
    "coupled_correction",
    "coupled_correction_cubic",
    "translation_correction",
    "translation_correction_cubic",
    "linear_weight",
    "cubic_weight",
    "valid_cubic_stencil",
    "sample_cubic_periodic_y",
    "spread_add_cubic_periodic_y",
    "gather_cubic_mac2d",
    "scatter_add_cubic_mac2d",
    "transverse_correction_cubic",
    "rigid_markers",
    "rigid_reaction",
    "slip_components",
    "mac_index",
    "valid_stencil",
    "sample_linear_periodic_y",
    "spread_add_linear_periodic_y",
    "gather_mac2d",
    "direct_forcing",
    "scatter_add_mac2d",
    "validate_mac2d",
]

_Real = wp.float64
_Field = wp.array3d(dtype=_Real)
_Points = wp.array2d(dtype=_Real)


@wp.struct
class Grid2D:
    origin: wp.vec2d
    spacing: wp.vec2d


def grid2d(*, origin=(0.0, 0.0), spacing=(1.0, 1.0)):
    """Constant grid metadata, independent of the device and array shape."""
    if len(origin) != 2 or not all(math.isfinite(v) for v in origin):
        raise ValueError("Expected two finite origin coordinates")
    if len(spacing) != 2 or not all(math.isfinite(v) and v > 0 for v in spacing):
        raise ValueError("Expected two positive finite grid spacings")
    grid = Grid2D()
    grid.origin = wp.vec2d(*origin)
    grid.spacing = wp.vec2d(*spacing)
    return grid


@wp.func
def linear_weight(x: _Real, i: int):
    """Compact linear basis at node i in dimensionless index coordinates."""
    return wp.max(_Real(0.0), _Real(1.0) - wp.abs(x - _Real(i)))


@wp.func
def mac_index(grid: Grid2D, k: int, x: _Real, y: _Real):
    """Physical marker position to index coordinates on face component k."""
    return wp.vec2d(
        (x - grid.origin[0]) / grid.spacing[0] - _Real(k) * _Real(0.5),
        (y - grid.origin[1]) / grid.spacing[1] - _Real(1 - k) * _Real(0.5),
    )


@wp.func
def valid_stencil(u: _Field, k: int, x: _Real, y: _Real):
    """Require both x neighbors. Bound y before converting to a Warp int32."""
    return (
        k >= 0
        and k < u.shape[0]
        and u.shape[2] > 0
        and x >= _Real(0.0)
        and x < _Real(u.shape[1] - 1)
        and wp.abs(y) < _Real(2147483646.0)
    )


@wp.func
def sample_linear_periodic_y(u: _Field, k: int, x: _Real, y: _Real):
    """Bilinear gather in component index coordinates. Invalid inputs yield NaN."""
    if not valid_stencil(u, k, x, y):
        return _Real(wp.nan)
    i, j = int(wp.floor(x)), int(wp.floor(y))
    n = u.shape[2]
    value = _Real(0.0)
    for a in range(2):
        for b in range(2):
            w = linear_weight(x, i + a) * linear_weight(y, j + b)
            value += w * u[k, i + a, ((j + b) % n + n) % n]
    return value


@wp.func
def spread_add_linear_periodic_y(out: _Field, k: int, x: _Real, y: _Real, value: _Real):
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
def _replay_spread(out: _Field, k: int, x: _Real, y: _Real, value: _Real):
    # Warp re-evaluates a function's return value during reverse mode.
    # Reproduce the validity predicate without applying atomic updates twice.
    return valid_stencil(out, k, x, y)


@wp.func
def cubic_weight(x: _Real, i: int):
    """Cardinal Catmull-Rom basis, C1 with signed outer lobes."""
    r = wp.abs(x - _Real(i))
    if r < _Real(1.0):
        return _Real(1.0) + r * r * (_Real(1.5) * r - _Real(2.5))
    if r < _Real(2.0):
        t = _Real(2.0) - r
        return _Real(0.5) * (_Real(1.0) - r) * t * t
    return _Real(0.0)


@wp.func
def valid_cubic_stencil(u: _Field, k: int, x: _Real, y: _Real):
    return (
        valid_stencil(u, k, x, y)
        and x >= _Real(1.0)
        and x < _Real(u.shape[1] - 2)
        and u.shape[2] >= 4
    )


@wp.func
def sample_cubic_periodic_y(u: _Field, k: int, x: _Real, y: _Real):
    """Bicubic gather in component index coordinates. Invalid inputs yield NaN."""
    if not valid_cubic_stencil(u, k, x, y):
        return _Real(wp.nan)
    i, j = int(wp.floor(x)) - 1, int(wp.floor(y)) - 1
    n = u.shape[2]
    value = _Real(0.0)
    for a in range(4):
        for b in range(4):
            w = cubic_weight(x, i + a) * cubic_weight(y, j + b)
            value += w * u[k, i + a, ((j + b) % n + n) % n]
    return value


@wp.func
def spread_add_cubic_periodic_y(out: _Field, k: int, x: _Real, y: _Real, value: _Real):
    """Atomic transpose gather. Return False without writing on invalid input."""
    if not valid_cubic_stencil(out, k, x, y):
        return False
    i, j = int(wp.floor(x)) - 1, int(wp.floor(y)) - 1
    n = out.shape[2]
    for a in range(4):
        for b in range(4):
            w = cubic_weight(x, i + a) * cubic_weight(y, j + b)
            wp.atomic_add(out, k, i + a, ((j + b) % n + n) % n, w * value)
    return True


@wp.func_replay(spread_add_cubic_periodic_y)
def _replay_cubic(out: _Field, k: int, x: _Real, y: _Real, value: _Real):
    # Warp re-evaluates a function's return value during reverse mode.
    # Reproduce the validity predicate without applying atomic updates twice.
    return valid_cubic_stencil(out, k, x, y)


@wp.kernel
def direct_forcing(
    sampled: _Points, target: _Points, gain: wp.array(dtype=_Real), impulse: _Points
):
    """One explicit correction per marker component, positive toward the fluid.

    gain contains one shared coefficient or one per marker, including any
    quadrature and mass factors. The caller handles projection and iteration.
    """
    m, k = wp.tid()
    if gain.shape[0] != 1 and gain.shape[0] != sampled.shape[0]:
        impulse[m, k] = _Real(wp.nan)
        return
    index = m
    if gain.shape[0] == 1:
        index = 0
    impulse[m, k] = gain[index] * (target[m, k] - sampled[m, k])


def validate_mac2d(field, points, values, *, valid=None):
    """Optional host metadata checks before launch. No coordinate readback."""
    if field.ndim != 3 or field.shape[0] != 2 or min(field.shape[1:]) < 2:
        raise ValueError("Expected a (2, nx, ny) field with nx and ny >= 2")
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 1:
        raise ValueError("Expected (count, 2) marker positions")
    arrays = [field, points, values]
    if any(a.dtype != wp.float64 for a in arrays):
        raise TypeError("IBM fields, positions and values must be float64")
    if valid is not None:
        if valid.dtype != wp.int32:
            raise TypeError("Validity array must be int32")
        arrays.append(valid)
    if any(a.shape != points.shape for a in arrays[2:]):
        raise ValueError("Marker arrays must have the same shape")
    if any(a.device != field.device for a in arrays):
        raise ValueError("All arrays must be on one device")
    if any(not a.is_contiguous for a in arrays):
        raise ValueError("Expected contiguous arrays")
    spans = sorted(
        (a.ptr, a.ptr + a.size * (4 if a.dtype == wp.int32 else 8)) for a in arrays
    )
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("Use non-overlapping buffers")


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
        valid: wp.array2d(dtype=wp.int32),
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
        old: wp.array(dtype=wp.vec2d),
        q: wp.array(dtype=wp.vec2d),
        dt: _Real,
        m: int,
        k: int,
        ndof: int,
    ):
        # Predicted geometry stays fixed during the correction iterations.
        x = markers[m, 0]
        y = markers[m, 1]
        lever = _Real(0.0)
        target = _Real(0.0)
        if ndof == 1:
            y = y + old[0][0] + dt * old[0][1]
            target = _Real(k) * q[0][1]
        else:
            x = x + old[0][0] + dt * old[0][1]
            y = y + old[1][0] + dt * old[1][1]
            target = q[k][1]
            if ndof == 3:
                rx = markers[m, 0] - _Real(u.shape[1]) * _Real(0.5)
                ry = markers[m, 1] - _Real(u.shape[2]) * _Real(0.5)
                lever = wp.vec2d(-ry, rx)[k]
        x -= _Real(k) * _Real(0.5)
        y -= _Real(1 - k) * _Real(0.5)
        error = sample(u, k, x, y) - target
        if ndof == 3:
            error -= lever * q[2][1]
        return wp.vec4d(x, y, error, lever)

    @wp.kernel
    def transverse_correction(
        u: _Field,
        markers: wp.array2d(dtype=_Real),
        old: wp.array(dtype=wp.vec2d),
        q: wp.array(dtype=wp.vec2d),
        dt: _Real,
        gain: _Real,
        delta: _Field,
        impulse: wp.array(dtype=_Real),
        slip: wp.array2d(dtype=_Real),
    ):
        """Frozen predicted geometry. Add fluid increments and opposite body impulse."""
        m, k = wp.tid()
        w = wall(u, markers, old, q, dt, m, k, 1)
        slip[m, k] = w[2]
        change = -gain * w[2]
        wp.atomic_add(impulse, k, -change)
        spread(delta, k, w[0], w[1], change)

    @wp.kernel
    def translation_correction(
        u: _Field,
        markers: wp.array2d(dtype=_Real),
        old: wp.array(dtype=wp.vec2d),
        q: wp.array(dtype=wp.vec2d),
        dt: _Real,
        gain: _Real,
        delta: _Field,
        impulse: wp.array(dtype=_Real),
        slip: wp.array2d(dtype=_Real),
    ):
        """Launch (count,2). State rows hold x and y displacement and velocity."""
        m, k = wp.tid()
        w = wall(u, markers, old, q, dt, m, k, 2)
        slip[m, k] = w[2]
        change = -gain * w[2]
        wp.atomic_add(impulse, k, -change)
        spread(delta, k, w[0], w[1], change)

    @wp.kernel
    def disk_correction(
        u: _Field,
        markers: wp.array2d(dtype=_Real),
        old: wp.array(dtype=wp.vec2d),
        q: wp.array(dtype=wp.vec2d),
        dt: _Real,
        gain: _Real,
        delta: _Field,
        impulse: wp.array(dtype=_Real),
        slip: wp.array2d(dtype=_Real),
    ):
        """Circular wall at grid center plus translation. Fixed angular quadrature."""
        m, k = wp.tid()
        w = wall(u, markers, old, q, dt, m, k, 3)
        slip[m, k] = w[2]
        change = -gain * w[2]
        wp.atomic_add(impulse, k, -change)
        wp.atomic_add(impulse, 2, -change * w[3])
        spread(delta, k, w[0], w[1], change)

    @wp.kernel
    def coupled_correction(
        u: _Field,
        markers: _Points,
        old: wp.array(dtype=wp.vec2d),
        q: wp.array(dtype=wp.vec2d),
        dt: _Real,
        gain: wp.array(dtype=_Real),
        delta: _Field,
        impulse: wp.array(dtype=_Real),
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

    return (
        gather_mac2d,
        scatter_add_mac2d,
        transverse_correction,
        translation_correction,
        disk_correction,
        coupled_correction,
    )


(
    gather_mac2d,
    scatter_add_mac2d,
    transverse_correction,
    translation_correction,
    disk_correction,
    coupled_correction,
) = _transfer_kernels(sample_linear_periodic_y, spread_add_linear_periodic_y)
(
    gather_cubic_mac2d,
    scatter_add_cubic_mac2d,
    transverse_correction_cubic,
    translation_correction_cubic,
    disk_correction_cubic,
    coupled_correction_cubic,
) = _transfer_kernels(sample_cubic_periodic_y, spread_add_cubic_periodic_y)


@wp.kernel
def rigid_markers(
    local: _Points,
    pose: wp.array(dtype=wp.vec3d),
    twist: wp.array(dtype=wp.vec3d),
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
def rigid_reaction(
    points: _Points,
    pose: wp.array(dtype=wp.vec3d),
    impulse: _Points,
    reaction: wp.array(dtype=_Real),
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
def slip_components(sampled: _Points, target: _Points, normals: _Points, out: _Points):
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
def ellipse_markers(
    center: wp.vec2d,
    axes: wp.array(dtype=_Real),
    markers: _Points,
    weights: wp.array(dtype=_Real),
):
    """Sample an axis-aligned ellipse at fixed angles. weights are arc lengths."""
    i = wp.tid()
    da = _Real(2.0) * _Real(wp.pi) / _Real(markers.shape[0])
    angle = _Real(i) * da
    c, s = wp.cos(angle), wp.sin(angle)
    a, b = axes[0], axes[1]
    markers[i, 0] = center[0] + a * c
    markers[i, 1] = center[1] + b * s
    weights[i] = da * wp.sqrt(a * a * s * s + b * b * c * c)
