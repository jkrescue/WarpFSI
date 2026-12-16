"""User-defined kernels and operator composition without Solver or Case."""

import numpy as np
import pytest
import warp as wp

from warp_fsi import _kernels as reference
from warp_fsi import ibm

Real = wp.float64
Grid = wp.array3d(dtype=Real)
Points = wp.array2d(dtype=Real)
Scalar = wp.array(dtype=Real)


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
    v = ibm.sample_linear_periodic_y(u, k, x, y)
    f = gain[0] * (target[m, k] - v)
    sampled[m, k] = v
    impulse[m, k] = f
    ibm.spread_add_linear_periodic_y(delta, k, x, y, f)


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


def _split(args, out):
    u, p, target, gain = args
    sampled, impulse, delta = out
    grid = ibm.grid2d()
    valid = wp.empty(p.shape, dtype=wp.int32, device=u.device)
    wp.launch(
        ibm.gather_mac2d,
        p.shape,
        inputs=[u, p, grid],
        outputs=[sampled],
        device=u.device,
    )
    wp.launch(
        ibm.direct_forcing,
        p.shape,
        inputs=[sampled, target, gain],
        outputs=[impulse],
        device=u.device,
    )
    wp.launch(
        ibm.scatter_add_mac2d,
        p.shape,
        inputs=[p, impulse, grid],
        outputs=[delta, valid],
        device=u.device,
    )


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
    before = [a.numpy().copy() for a in (*args, *out, loss)]
    tape.backward(loss=loss)
    for a, expected in zip((*args, *out, loss), before):
        np.testing.assert_array_equal(a.numpy(), expected)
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
            w = ibm.linear_weight(x, i + a) * ibm.linear_weight(y, j + b)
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


def test_nonunit_grid(device):
    # Build dense weights independently of the Warp stencil implementation.
    rng = np.random.default_rng(901)
    origin = np.array([-2.0, 3.0])
    spacing = np.array([0.31, 0.24])
    grid = ibm.grid2d(origin=origin, spacing=spacing)
    positions = np.array([[1.21, -0.33], [3.5, 6.99], [2.33, 7.18], [4.21, 14.27]])
    field = rng.normal(size=(2, 8, 7))
    point_force = rng.normal(size=positions.shape)
    initial = rng.normal(size=field.shape)
    i, j = np.indices(field.shape[1:])
    expected = np.zeros_like(positions)
    correction = np.zeros_like(initial)
    for m, (x, y) in enumerate(positions):
        for k in range(2):
            dx = np.abs(i + k * 0.5 - x)
            dy = np.abs((j + (1 - k) * 0.5 - y + 3.5) % 7 - 3.5)
            w = np.maximum(1 - dx, 0) * np.maximum(1 - dy, 0)
            expected[m, k] = np.sum(w * field[k])
            correction[k] += point_force[m, k] * w
    with wp.ScopedDevice(device):
        u, p, f, d = [
            wp.array(a.copy(), dtype=Real)
            for a in (field, positions * spacing + origin, point_force, initial)
        ]
        sampled = wp.empty_like(p)
        valid = wp.empty(p.shape, dtype=wp.int32)
        ibm.validate_mac2d(u, p, sampled)
        ibm.validate_mac2d(d, p, f, valid=valid)
        wp.launch(ibm.gather_mac2d, p.shape, inputs=[u, p, grid], outputs=[sampled])
        for _ in range(2):
            wp.launch(
                ibm.scatter_add_mac2d, p.shape, inputs=[p, f, grid], outputs=[d, valid]
            )
        np.testing.assert_equal(valid.numpy(), 1)
        np.testing.assert_allclose(sampled.numpy(), expected, rtol=0, atol=1e-13)
        np.testing.assert_allclose(
            d.numpy(), initial + 2 * correction, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            correction.sum(axis=(1, 2)), point_force.sum(axis=0), atol=1e-13
        )
        np.testing.assert_equal(u.numpy(), field)


def test_invalid_stencil(device):
    with wp.ScopedDevice(device):
        coords = [
            [0.25, 2.0],
            [7.1, 2.0],
            [np.nan, 0.0],
            [3.0, np.inf],
            [-1.0, 3.0],
            [2.0, -1.2],
        ]
        p = wp.array(coords, dtype=Real)
        u = wp.ones((2, 8, 6), dtype=Real)
        vals = wp.ones_like(p)
        samples = wp.empty_like(p)
        delta = wp.zeros_like(u)
        valid = wp.empty(p.shape, dtype=wp.int32)
        grid = ibm.grid2d()
        wp.launch(ibm.gather_mac2d, p.shape, inputs=[u, p, grid], outputs=[samples])
        wp.launch(
            ibm.scatter_add_mac2d,
            p.shape,
            inputs=[p, vals, grid],
            outputs=[delta, valid],
        )
        mask = np.array([[1, 0], [0, 1], [0, 0], [0, 0], [0, 0], [1, 1]])
        np.testing.assert_equal(valid.numpy(), mask)
        np.testing.assert_equal(np.isfinite(samples.numpy()), mask.astype(bool))
        np.testing.assert_allclose(
            delta.numpy().sum(axis=(1, 2)), mask.sum(axis=0), atol=1e-13
        )


def test_metadata(device):
    u, p, v, _ = _inputs(device)
    with pytest.raises(ValueError, match="non-overlapping"):
        ibm.validate_mac2d(u, p, p)
    with pytest.raises(TypeError, match="float64"):
        ibm.validate_mac2d(u, p, wp.empty(p.shape, dtype=wp.float32, device=device))
    with pytest.raises(ValueError, match="shape"):
        ibm.validate_mac2d(u, p, v[:2])
    with pytest.raises(TypeError, match="int32"):
        ibm.validate_mac2d(u, p, v, valid=v)
    with pytest.raises(ValueError):
        ibm.grid2d(spacing=(1, 0))
    with pytest.raises(ValueError):
        ibm.grid2d(origin=(np.nan, 0))
    if u.device.is_cuda:
        with pytest.raises(ValueError, match="device"):
            ibm.validate_mac2d(u, p, wp.empty(v.shape, dtype=Real, device="cpu"))


def test_split_graph_and_stream(device):
    if not wp.get_device(device).is_cuda:
        pytest.skip("CUDA graph")
    prev = wp.get_stream(device)
    stream = wp.Stream(device)
    with wp.ScopedStream(stream):
        u, p, v, _ = _inputs(device)
        samples = wp.empty_like(v)
        valid = wp.empty(v.shape, dtype=wp.int32, device=device)
        d = wp.zeros_like(u)
        grid = ibm.grid2d()

        def run():
            d.zero_()
            wp.launch(
                ibm.gather_mac2d,
                p.shape,
                inputs=[u, p, grid],
                outputs=[samples],
                device=device,
            )
            wp.launch(
                ibm.scatter_add_mac2d,
                p.shape,
                inputs=[p, samples, grid],
                outputs=[d, valid],
                device=device,
            )

        run()
        baseline = d.numpy().copy()
        with wp.ScopedCapture(stream=stream) as cap:
            run()
        for value in (0.0, 2.0, -1.0):
            u.fill_(value)
            wp.capture_launch(cap.graph, stream=stream)
            np.testing.assert_allclose(samples.numpy(), value, atol=1e-14)
            np.testing.assert_allclose(
                d.numpy().sum(axis=(1, 2)), p.shape[0] * value, atol=1e-13
            )
            assert valid.numpy().all()
        assert np.linalg.norm(baseline) > 0
    assert wp.get_stream(device) == prev


def test_marker_gains(device):
    _, _, v, _ = _inputs(device)
    with wp.ScopedDevice(device):
        weights = np.array([0.0, 0.5, 1.0, 1.2])
        gain = wp.array(weights, dtype=Real)
        target = wp.zeros_like(v)
        impulse = wp.empty_like(v)
        wp.launch(
            ibm.direct_forcing, v.shape, inputs=[v, target, gain], outputs=[impulse]
        )
        np.testing.assert_allclose(
            impulse.numpy(), -weights[:, None] * v.numpy(), atol=1e-14
        )


def test_seeded_scatter_preserves_forward_buffers(device):
    u, p, _, _ = _inputs(device)
    with wp.ScopedDevice(device):
        values = wp.ones(p.shape, dtype=Real, requires_grad=True)
        dest = wp.ones(u.shape, dtype=Real, requires_grad=True)
        valid = wp.empty(p.shape, dtype=wp.int32)
        with wp.Tape() as tape:
            wp.launch(
                ibm.scatter_add_mac2d,
                p.shape,
                inputs=[p, values, ibm.grid2d()],
                outputs=[dest, valid],
            )
        before = dest.numpy().copy()
        for _ in range(2):
            tape.zero()
            tape.backward(grads={dest: wp.ones_like(dest)})
            np.testing.assert_array_equal(dest.numpy(), before)
            np.testing.assert_allclose(values.grad.numpy(), 1.0, rtol=0, atol=1e-13)
