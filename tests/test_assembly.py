"""Executable design probe. No new public API or dependency on Solver/Case."""

import numpy as np
import pytest
import warp as wp

from warp_fsi import _kernels as reference

Real = wp.float64
Grid = wp.array3d(dtype=Real)
Points = wp.array2d(dtype=Real)
Scalar = wp.array(dtype=Real)


@wp.func
def _weight(x: Real, i: int):
    # Two-point linear basis. Caller supplies floor(x) or floor(x)+1.
    return Real(1.0) - wp.abs(x - Real(i))


@wp.func
def _sample(u: Grid, k: int, x: Real, y: Real):
    i, j = int(wp.floor(x)), int(wp.floor(y))
    n = u.shape[2]
    value = Real(0.0)
    for a in range(2):
        for b in range(2):
            w = _weight(x, i + a) * _weight(y, j + b)
            value += w * u[k, i + a, ((j + b) % n + n) % n]
    return value


@wp.func
def _spread_add(out: Grid, k: int, x: Real, y: Real, impulse: Real):
    i, j = int(wp.floor(x)), int(wp.floor(y))
    n = out.shape[2]
    for a in range(2):
        for b in range(2):
            w = _weight(x, i + a) * _weight(y, j + b)
            wp.atomic_add(out, k, i + a, ((j + b) % n + n) % n, w * impulse)


@wp.kernel
def _custom_boundary(
    u: Grid,
    points: Points,
    target: Points,
    gain: Scalar,
    sampled: Points,
    impulse: Points,
    delta: Grid,
):
    # The application owns the staggered offsets, target velocity and forcing.
    m, k = wp.tid()
    x = points[m, 0] - Real(k) * Real(0.5)
    y = points[m, 1] - Real(1 - k) * Real(0.5)
    v = _sample(u, k, x, y)
    f = gain[0] * (target[m, k] - v)
    sampled[m, k] = v
    impulse[m, k] = f
    _spread_add(delta, k, x, y, f)


@wp.kernel
def _objective(delta: Grid, probe: Grid, loss: Scalar):
    k, i, j = wp.tid()
    wp.atomic_add(loss, 0, delta[k, i, j] * probe[k, i, j])


def _inputs(device, requires_grad=False):
    rng = np.random.default_rng(42)
    # Overlapping stencils, noncircular geometry and a transverse periodic seam.
    points = np.array([[3.23, 0.18], [3.62, 0.34], [7.11, 15.81], [9.77, 6.23]])
    return [
        wp.array(a, dtype=Real, device=device, requires_grad=requires_grad)
        for a in (
            rng.normal(size=(2, 16, 16)),
            points,
            rng.normal(size=points.shape),
            [0.37],
        )
    ]


def _outputs(args, grad=False):
    u, points, _, _ = args
    return [wp.zeros_like(a, requires_grad=grad) for a in (points, points, u)]


def _launch(args, out):
    wp.launch(
        _custom_boundary, out[0].shape, inputs=args, outputs=out, device=args[0].device
    )


@wp.kernel
def _gather(u: Grid, points: Points, sampled: Points):
    m, k = wp.tid()
    sampled[m, k] = _sample(
        u, k, points[m, 0] - Real(k) * Real(0.5), points[m, 1] - Real(1 - k) * Real(0.5)
    )


@wp.kernel
def _law(sampled: Points, target: Points, gain: Scalar, impulse: Points):
    m, k = wp.tid()
    impulse[m, k] = gain[0] * (target[m, k] - sampled[m, k])


@wp.kernel
def _scatter(points: Points, impulse: Points, delta: Grid):
    m, k = wp.tid()
    _spread_add(
        delta,
        k,
        points[m, 0] - Real(k) * Real(0.5),
        points[m, 1] - Real(1 - k) * Real(0.5),
        impulse[m, k],
    )


def _split(args, out):
    u, p, target, gain = args
    sampled, impulse, delta = out
    wp.launch(_gather, p.shape, inputs=[u, p], outputs=[sampled], device=u.device)
    wp.launch(
        _law,
        p.shape,
        inputs=[sampled, target, gain],
        outputs=[impulse],
        device=u.device,
    )
    wp.launch(_scatter, p.shape, inputs=[p, impulse], outputs=[delta], device=u.device)


def test_assembly_matches_reference(device):
    args = _inputs(device)
    u, p, target, gain = args
    target.zero_()
    out = _outputs(args)
    _launch(args, out)
    other = _outputs(args)
    _split(args, other)
    for a, b in zip(out, other):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=0, atol=1e-13)
    sampled, impulse, delta = [v.numpy() for v in out]
    q = wp.zeros(1, dtype=wp.vec2d, device=device)
    du = wp.zeros_like(u)
    reaction = wp.zeros(2, dtype=Real, device=device)
    slip = wp.zeros_like(p)
    wp.launch(
        reference.boundary,
        p.shape,
        inputs=[u, p, q, q, 0.0, float(gain.numpy()[0])],
        outputs=[du, reaction, slip],
        device=device,
    )
    np.testing.assert_allclose(delta, du.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(sampled, slip.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(impulse.sum(axis=0), -reaction.numpy(), atol=1e-13)
    # Unit cell volumes. Marker inputs already include quadrature weights.
    assert np.vdot(sampled, impulse) == pytest.approx(
        np.vdot(u.numpy(), delta), abs=1e-13, rel=0
    )


@pytest.mark.parametrize("assemble", [_launch, _split])
def test_user_tape(device, assemble):
    args = _inputs(device, True)
    out = _outputs(args, True)
    rng = np.random.default_rng(1)
    probe = wp.array(rng.normal(size=args[0].shape), dtype=Real, device=device)
    loss = wp.zeros(1, dtype=Real, requires_grad=True, device=device)
    with wp.Tape() as tape:
        assemble(args, out)
        wp.launch(
            _objective,
            out[-1].shape,
            inputs=[out[-1], probe],
            outputs=[loss],
            device=device,
        )
    tape.backward(loss=loss)
    for i, a in enumerate(args):
        direction = rng.normal(size=a.shape)
        ad = np.vdot(a.grad.numpy(), direction)

        def evaluate(eps):
            trial = args.copy()
            trial[i] = wp.array(a.numpy() + eps * direction, dtype=Real, device=device)
            outputs = _outputs(trial)
            assemble(trial, outputs)
            return np.vdot(outputs[-1].numpy(), probe.numpy())

        fd = (evaluate(1e-6) - evaluate(-1e-6)) / 2e-6
        print(assemble.__name__, i, ad, fd, abs(ad - fd))
        assert abs(fd) > 1e-6
        assert ad == pytest.approx(fd, rel=1e-7, abs=1e-9)


def test_user_graph(device):
    if not wp.get_device(device).is_cuda:
        pytest.skip("CUDA graph")
    args = _inputs(device)
    out = _outputs(args)
    _launch(args, out)
    first = out[-1].numpy().copy()
    with wp.ScopedCapture(device=device) as capture:
        out[-1].zero_()
        _launch(args, out)
    for scale in (2.0, -1.0, 1.0):
        args[-1].fill_(0.37 * scale)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(
            out[-1].numpy(), scale * first, rtol=1e-12, atol=1e-13
        )


@wp.kernel
def _collocated(
    u: wp.array2d(dtype=wp.vec2d),
    p: Points,
    traction: wp.array(dtype=wp.vec2d),
    ds: Scalar,
    area: Real,
    samples: wp.array(dtype=wp.vec2d),
    density: wp.array2d(dtype=wp.vec2d),
):
    # A different application stores vectors at cell centers in physical units.
    m = wp.tid()
    x = p[m, 0] / Real(0.5) - Real(0.5)
    y = p[m, 1] / Real(0.25) - Real(0.5)
    i, j = int(wp.floor(x)), int(wp.floor(y))
    velocity = wp.vec2d()
    for a in range(2):
        for b in range(2):
            w = _weight(x, i + a) * _weight(y, j + b)
            velocity += w * u[i + a, j + b]
            wp.atomic_add(density, i + a, j + b, traction[m] * (w * ds[m] / area))
    samples[m] = velocity


def test_collocated_power(device):
    rng = np.random.default_rng(17)
    u = rng.normal(size=(11, 7, 2))
    xy = np.array([[1.1, 0.41], [1.29, 0.45], [3.64, 1.08]])
    f = rng.normal(size=xy.shape)
    ds = np.array([0.37, 0.18, 0.67])
    area = 0.5 * 0.25
    with wp.ScopedDevice(device):
        density = wp.zeros(u.shape[:2], dtype=wp.vec2d)
        samples = wp.zeros(len(ds), dtype=wp.vec2d)
        wp.launch(
            _collocated,
            len(ds),
            inputs=[
                wp.array(u, dtype=wp.vec2d),
                wp.array(xy, dtype=Real),
                wp.array(f, dtype=wp.vec2d),
                wp.array(ds, dtype=Real),
                area,
            ],
            outputs=[samples, density],
        )
        marker_power = np.vdot(samples.numpy(), ds[:, None] * f)
        grid_power = area * np.vdot(u, density.numpy())
        assert grid_power == pytest.approx(marker_power, abs=1e-13, rel=0)
        np.testing.assert_allclose(
            area * density.numpy().sum(axis=(0, 1)),
            (ds[:, None] * f).sum(axis=0),
            atol=1e-13,
            rtol=0,
        )
