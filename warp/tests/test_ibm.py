# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import unittest
from contextlib import nullcontext

import numpy as np

import warp as wp
import warp.ibm
from warp.examples.ibm import (
    _volume,
    example_coast,
    example_cylinder,
    example_identify,
    example_mixer,
    example_spin,
    example_support,
    example_tandem,
    example_torus,
)
from warp.examples.ibm.example_damping import simulate
from warp.examples.ibm.example_shape import evaluate
from warp.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


@wp.kernel
def stationary_wall(
    u: wp.array3d[wp.float64],
    points: wp.array2d[wp.float64],
    grid: wp.ibm.Grid2D,
    delta: wp.array3d[wp.float64],
):
    m, k = wp.tid()
    xy = wp.ibm.mac_index(grid, k, points[m, 0], points[m, 1])
    v = wp.ibm.sample_linear_periodic_y(u, k, xy[0], xy[1])
    wp.ibm.spread_add_linear_periodic_y(delta, k, xy[0], xy[1], -v)


def test_staggered(test, device):
    """Use an affine field to distinguish the face offsets on a nonuniform mesh."""
    grid = wp.ibm.make_grid_2d(origin=(1.0, -2.0), spacing=(2.0, 0.5))
    i, j = np.indices((8, 8))
    u = wp.array(np.stack([i + 2 * j, 3 * i - j]), dtype=wp.float64, device=device)
    x = wp.array([[5.5, -0.25]], dtype=wp.float64, device=device, requires_grad=True)
    velocity = wp.empty_like(x)
    with wp.Tape() as tape:
        wp.launch(wp.ibm.gather_mac2d, x.shape, inputs=[u, x, grid], outputs=[velocity], device=device)
    np.testing.assert_allclose(velocity.numpy(), [[8.25, 1.75]])
    tape.backward(grads={velocity: wp.ones_like(velocity)})
    np.testing.assert_allclose(x.grad.numpy(), [[2.0, 2.0]])


def test_transfer_bases(test, device):
    """Check overlapping stencils across the seam and the position adjoint."""
    with test.assertRaises(ValueError):
        wp.ibm.get_transfer_kernels("unknown")
    with wp.ScopedDevice(device):
        grid = wp.ibm.make_grid_2d()
        u = wp.array(np.random.default_rng(71).normal(size=(2, 8, 8)), dtype=wp.float64)
        points = np.array([[3.23, -0.34], [4.62, 7.8]])
        x = wp.array(points, dtype=wp.float64, requires_grad=True)
        f = wp.array([[0.8, -0.3], [-0.5, 1.1]], dtype=wp.float64)
        valid = wp.empty(x.shape, dtype=wp.int32)
        for basis in ("linear", "catmull_rom", "peskin4"):
            gather, scatter = wp.ibm.get_transfer_kernels(basis)
            delta = wp.zeros_like(u, requires_grad=True)

            def work(coords, gather=gather):
                v = wp.empty_like(f)
                wp.launch(gather, x.shape, [u, wp.array(coords, dtype=wp.float64), grid], [v])
                return np.sum(v.numpy() * f.numpy())

            with wp.Tape() as tape:
                wp.launch(scatter, x.shape, [x, f, grid], [delta, valid])
            before = delta.numpy().copy()
            np.testing.assert_array_equal(valid.numpy(), 1)
            np.testing.assert_allclose(before.sum(axis=(1, 2)), f.numpy().sum(axis=0), atol=1e-13, rtol=0)
            test.assertAlmostEqual(work(points), np.sum(before * u.numpy()), places=12)
            x.grad.zero_()
            tape.backward(grads={delta: u})
            np.testing.assert_array_equal(delta.numpy(), before)
            for idx in np.ndindex(points.shape):
                dx = np.zeros_like(points)
                dx[idx] = 1e-6
                fd = (work(points + dx) - work(points - dx)) / 2e-6
                test.assertAlmostEqual(x.grad.numpy()[idx], fd, delta=1e-8)


def test_peskin_weights(test, device):
    """Check Peskin's four defining conditions on each staggered axis."""
    with wp.ScopedDevice(device):
        _, scatter = wp.ibm.get_transfer_kernels("peskin4")
        grid = wp.ibm.make_grid_2d()
        valid = wp.empty((1, 2), dtype=wp.int32)
        f = wp.ones((1, 2), dtype=wp.float64)
        for pos in ((3.0, 4.0), (3.25, 4.73), (3.5, 4.5)):
            x = wp.array([pos], dtype=wp.float64)
            delta = wp.zeros((2, 8, 8), dtype=wp.float64)
            wp.launch(scatter, x.shape, [x, f, grid], [delta, valid])
            for k, field in enumerate(delta.numpy()):
                test.assertGreaterEqual(field.min(), 0)
                for axis in range(2):
                    w = field.sum(axis=1 - axis)
                    index = pos[axis] - 0.5 * (k != axis)
                    test.assertAlmostEqual(w[::2].sum(), 0.5, places=13)
                    test.assertAlmostEqual(w[1::2].sum(), 0.5, places=13)
                    test.assertAlmostEqual(w @ np.arange(8), index, places=13)
                    test.assertAlmostEqual(w @ w, 0.375, places=13)
        for shape, pos in [((2, 8, 8), (0.75, 3.0)), ((2, 8, 3), (3.0, 1.0))]:
            delta = wp.zeros(shape, dtype=wp.float64)
            x = wp.array([pos], dtype=wp.float64)
            wp.launch(scatter, x.shape, [x, f, grid], [delta, valid])
            np.testing.assert_array_equal(valid.numpy(), 0)
            np.testing.assert_array_equal(delta.numpy(), 0)


def test_power(test, device):
    """Overlapping marker stencils cross the periodic seam."""
    grid = wp.ibm.make_grid_2d()
    rng = np.random.default_rng(42)
    u = wp.array(rng.normal(size=(2, 8, 8)), dtype=wp.float64, device=device)
    x = wp.array([[3.2, -0.3], [3.7, 7.8]], dtype=wp.float64, device=device)
    v = wp.empty_like(x)
    target = wp.zeros_like(x)
    gain = wp.array([1.0], dtype=wp.float64, device=device, requires_grad=True)
    f = wp.empty_like(x, requires_grad=True)
    delta = wp.zeros_like(u, requires_grad=True)
    valid = wp.empty(x.shape, dtype=wp.int32, device=device)
    with wp.Tape() as tape:
        wp.launch(wp.ibm.gather_mac2d, x.shape, inputs=[u, x, grid], outputs=[v], device=device)
        wp.launch(wp.ibm.compute_direct_forcing, x.shape, inputs=[v, target, gain], outputs=[f], device=device)
        wp.launch(wp.ibm.scatter_add_mac2d, x.shape, inputs=[x, f, grid], outputs=[delta, valid], device=device)
    test.assertTrue(valid.numpy().all())
    expected = -np.sum(v.numpy() ** 2)
    before = delta.numpy().copy()
    test.assertAlmostEqual(np.sum(u.numpy() * before), expected)
    tape.backward(grads={delta: u})
    test.assertAlmostEqual(gain.grad.numpy()[0], expected)
    np.testing.assert_array_equal(delta.numpy(), before)
    fused = wp.zeros_like(u)
    wp.launch(stationary_wall, x.shape, inputs=[u, x, grid], outputs=[fused], device=device)
    np.testing.assert_allclose(fused.numpy(), before, atol=1e-14)


def test_invalid_stencil(test, device):
    grid = wp.ibm.make_grid_2d()
    x = wp.array([[0.25, 2.0], [7.25, 4.0]], dtype=wp.float64, device=device)
    u = wp.ones((2, 8, 8), dtype=wp.float64, device=device)
    v = wp.empty_like(x)
    valid = wp.empty(x.shape, dtype=wp.int32, device=device)
    wp.launch(wp.ibm.gather_mac2d, x.shape, inputs=[u, x, grid], outputs=[v], device=device)
    np.testing.assert_allclose(v.numpy(), [[1.0, np.nan], [np.nan, 1.0]])
    delta = wp.zeros_like(u)
    wp.launch(wp.ibm.scatter_add_mac2d, x.shape, inputs=[x, v, grid], outputs=[delta, valid], device=device)
    np.testing.assert_array_equal(valid.numpy(), [[1, 0], [0, 1]])
    test.assertEqual(delta.numpy().sum(), 2.0)


def test_ellipse_sensitivities(test, device):
    plan = wp.ibm.PressureProjector(32, device=device, inlet=True, backend="warp")
    field = np.zeros((2, 32, 32))
    field[0] = 0.1
    initial = (
        wp.array(field, dtype=wp.float64, device=device),
        wp.array([[0.06, 0.01], [0.2, -0.01]], dtype=wp.vec2d, device=device),
    )
    x = np.array([4.2, 3.8, 48.0, 0.3, 0.5, 0.02, 0.1])

    def run(x, **kw):
        return evaluate(plan, initial, x[2:5], x[5], x[6], x[:2], 0.5, 32, 11, **kw)

    value, g = run(x, gradient=True)
    for interval in (1, 4, 16):
        c, grad = run(x, gradient=True, interval=interval)
        np.testing.assert_allclose(c, value, rtol=1e-12)
        np.testing.assert_allclose(grad, g, rtol=1e-10, atol=1e-12)
    for i, d in enumerate(np.diag(1.0e-5 * x)):
        fd = (run(x + d) - run(x - d)) / (2 * d[i])
        test.assertGreater(abs(fd), 1.0e-5)
        np.testing.assert_allclose(g[i], fd, rtol=1.0e-6, atol=1.0e-9)

    # Perturb geometry, material and flow together. A correct first derivative
    # leaves a quadratic remainder as the directional step is halved.
    direction = x * np.array([0.3, -0.4, -0.2, 0.7, 0.18, 0.6, -0.3])
    steps = 1e-3 * 0.5 ** np.arange(5)
    residual = np.abs([run(x + h * direction) - value - h * (g @ direction) for h in steps])
    np.testing.assert_allclose(np.log2(residual[:-1] / residual[1:]), 2.0, atol=0.2, rtol=0)


def test_circle_equivalence(test, device):
    with wp.ScopedDevice(device):
        p = wp.array([36.0, 0.2, 0.1], dtype=wp.float64)
        radii = wp.array([4.0, 4.0], dtype=wp.float64)
        points = wp.empty((30, 2), dtype=wp.float64)
        weights = wp.empty(30, dtype=wp.float64)
        gain = wp.empty(1, dtype=wp.float64)
        wp.launch(
            wp.ibm.sample_ellipse_markers,
            30,
            inputs=[wp.vec2d(0.0, 0.0), radii],
            outputs=[points, weights],
        )
        wp.launch(wp.ibm.compute_coupling_gain, 1, inputs=[p, 0.5, 4.0, 30], outputs=[gain])
        np.testing.assert_allclose(np.linalg.norm(points.numpy(), axis=1), 4.0, rtol=1.0e-12)
        np.testing.assert_allclose(weights.numpy().sum(), 8 * np.pi, rtol=1e-12)
        np.testing.assert_allclose(
            wp.ibm.compute_marker_gains(p, 0.5, weights).numpy(),
            gain.numpy()[0],
            rtol=1.0e-12,
        )


def test_rigid_reaction(test, device):
    with wp.ScopedDevice(device):
        local = wp.array([[1.0, 0.0], [0.0, 2.0]], dtype=wp.float64)
        pose = wp.array([[3.0, 2.0, np.pi / 2]], dtype=wp.vec3d)
        twist = wp.array([[2.0, 1.0, 0.5]], dtype=wp.vec3d)
        points = wp.empty_like(local)
        wall = wp.empty_like(local)
        wp.launch(wp.ibm.transform_rigid_markers, 2, inputs=[local, pose, twist], outputs=[points, wall])
        np.testing.assert_allclose(points.numpy(), [[3, 3], [1, 2]], atol=1e-14)
        np.testing.assert_allclose(wall.numpy(), [[1.5, 1], [2, 0]], atol=1e-14)
        force = wp.array([[2.0, 0.0], [0.0, 3.0]], dtype=wp.float64)
        reaction = wp.zeros(3, dtype=wp.float64)
        wp.launch(wp.ibm.accumulate_rigid_reaction, 2, inputs=[points, pose, force], outputs=[reaction])
        np.testing.assert_allclose(reaction.numpy(), [-2, -3, 8], atol=1e-14)


def test_pressure_projection(test, device, backend):
    """Check the Poisson residual and transpose on an odd grid for both boundary conditions."""
    if backend == "fft" and wp.get_device(device).is_cuda and importlib.util.find_spec("cupy") is None:
        test.skipTest("CUDA FFT requires CuPy")
    n = 11
    rng = np.random.default_rng(91)
    field = rng.standard_normal((2, n, n))
    probe = rng.standard_normal(field.shape)
    with wp.ScopedDevice(device):
        for inlet in (False, True):
            plan = wp.ibm.PressureProjector(n, inlet=inlet, backend=backend)
            u = wp.array(field, dtype=wp.float64, requires_grad=True)
            out = wp.empty_like(u)
            rhs = wp.empty((n, n), dtype=wp.float64, requires_grad=True)
            phi = wp.empty_like(rhs)
            with wp.Tape() as tape:
                plan(u, out, rhs=rhs, phi=phi, tape=tape)
            result = out.numpy()
            p = phi.numpy()
            # Neumann at the inlet and zero pressure at the outlet face.
            left, right = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
            if inlet:
                left[0], right[-1] = p[0], -p[-1]
                np.testing.assert_array_equal(result[0, 0], field[0, 0])
            else:
                test.assertAlmostEqual(p.mean(), 0.0)
            laplacian = left + right + np.roll(p, 1, axis=1) + np.roll(p, -1, axis=1) - 4 * p
            np.testing.assert_allclose(laplacian, rhs.numpy(), rtol=0, atol=1e-12)
            next_x = np.roll(result[0], -1, axis=0)
            if inlet:
                next_x[-1] = field[0, -1] + 2 * p[-1]
            divergence = next_x - result[0] + np.roll(result[1], -1, axis=1) - result[1]
            np.testing.assert_allclose(divergence, 0, atol=1e-12)
            tape.backward(grads={out: wp.array(probe, dtype=wp.float64)})
            np.testing.assert_allclose(np.sum(result * probe), np.sum(field * u.grad.numpy()), atol=1e-11, rtol=0)


def test_fft_reuse(test, device, inlet):
    """Check scratch reuse before backward, including a preexisting gradient."""
    if importlib.util.find_spec("cupy") is None:
        test.skipTest("CUDA FFT requires CuPy")
    rng = np.random.default_rng(42)
    with wp.ScopedDevice(device):
        for n in (17, 64, 127, 256):
            plan = wp.ibm.PressureProjector(n, inlet=inlet, backend="fft")
            reference = wp.ibm.PressureProjector(n, device="cpu", inlet=inlet, backend="fft")
            data, seed, initial = rng.standard_normal((3, n, n))
            rhs = wp.array(data, dtype=wp.float64, requires_grad=True)
            phi = wp.empty_like(rhs)
            with wp.Tape() as tape:
                plan.poisson(rhs, phi, tape=tape)
            probe = wp.array(seed, dtype=wp.float64)
            plan.poisson(probe, wp.empty_like(probe))
            rhs.grad.assign(initial)
            tape.backward(grads={phi: probe})
            np.testing.assert_array_equal(rhs.numpy(), data)
            np.testing.assert_allclose(phi.numpy(), reference.solve(data), atol=1e-10, rtol=1e-11)
            np.testing.assert_allclose(rhs.grad.numpy(), initial + reference.solve(seed), atol=1e-10, rtol=1e-11)


def test_fft_streams(test, device, inlet):
    """Replay independent graphs on two streams with distinct input fields."""
    if importlib.util.find_spec("cupy") is None:
        test.skipTest("CUDA FFT requires CuPy")
    n = 64
    reference = wp.ibm.PressureProjector(n, device="cpu", inlet=inlet, backend="fft")
    rng = np.random.default_rng(63)
    jobs = []
    for stream in (wp.Stream(device), wp.Stream(device)):
        with wp.ScopedStream(stream):
            plan = wp.ibm.PressureProjector(n, inlet=inlet, backend="fft")
            rhs = wp.zeros((n, n), dtype=wp.float64)
            phi = wp.empty_like(rhs)
            plan.poisson(rhs, phi)
            with wp.ScopedCapture() as capture:
                plan.poisson(rhs, phi)
            data = rng.standard_normal((n, n))
            rhs.assign(data)
            jobs.append((stream, plan, rhs, phi, capture.graph, data))
    for _ in range(8):
        for stream, _, _, _, graph, _ in jobs:
            wp.capture_launch(graph, stream=stream)
    for stream, _, _, phi, _, data in jobs:
        wp.synchronize_stream(stream)
        np.testing.assert_allclose(phi.numpy(), reference.solve(data), atol=1e-10, rtol=1e-11)


def test_correction_gains(test, device, basis=None):
    """Differentiate each sweep and marker independently through the pressure solve."""
    n = 16
    with wp.ScopedDevice(device):
        plan = wp.ibm.PressureProjector(n, inlet=True)
        u = wp.zeros((2, n, n), dtype=wp.float64)
        markers = wp.array([[5.25, 8.1], [6.5, 8.5]], dtype=wp.float64)
        q = wp.array([[0.02, 0.09]], dtype=wp.vec2d)
        force = wp.zeros((1, 1), dtype=wp.float64)
        material = wp.array([10.0, 0.2, 0.4], dtype=wp.float64)
        nu = wp.array([0.02], dtype=wp.float64)

        def step(gain, tape=None):
            return wp.ibm.advance_coupled(
                plan, u, q, markers, force, 0, material, nu, gain, 0.5, tape=tape, iters=2, basis=basis
            )

        if basis is None:
            with test.assertRaisesRegex(ValueError, "not both"):
                wp.ibm.advance_coupled(
                    plan,
                    u,
                    q,
                    markers,
                    force,
                    0,
                    material,
                    nu,
                    wp.ones(1, dtype=wp.float64),
                    0.5,
                    cubic=True,
                    basis="linear",
                )
        for shape in ((1,), (2,)):
            shared = wp.ones(shape, dtype=wp.float64)
            rows = wp.ones((2, *shape), dtype=wp.float64)
            for a, b in zip(step(shared), step(rows), strict=True):
                np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-14, rtol=0)
        for shape in ((3, 1), (2, 3), (1, 2, 1)):
            with test.assertRaises(ValueError):
                step(wp.ones(shape, dtype=wp.float64))

        weights = np.array([[0.7, 0.9], [1.2, 1.6]])
        gain = wp.array(weights, dtype=wp.float64, requires_grad=True)
        with wp.Tape() as tape:
            _, body = step(gain, tape)
        tape.backward(grads={body: wp.ones_like(body)})
        for ij in np.ndindex(weights.shape):
            offset = np.zeros_like(weights)
            offset[ij] = 1e-5
            plus, minus = [step(wp.array(weights + d, dtype=wp.float64))[1].numpy().sum() for d in (offset, -offset)]
            test.assertAlmostEqual(gain.grad.numpy()[ij], (plus - minus) / 2e-5, delta=1e-9)

        # Reuse the same schedule on each step and across checkpoint boundaries.
        def advance(i, state, local):
            return wp.ibm.advance_coupled(plan, *state, markers, force, 0, material, nu, gain, 0.5, tape=local, iters=2)

        gain.grad.zero_()
        state = (u, q)
        with wp.Tape() as full:
            for i in range(3):
                state = advance(i, state, full)
        full.backward(grads={state[1]: wp.ones_like(q)})
        reference = gain.grad.numpy().copy()
        gain.grad.zero_()
        replay = wp.Tape()
        _, end = wp.ibm.integrate_checkpointed(advance, (u, q), 3, interval=2, tape=replay, parameters=[gain])
        replay.backward(grads={end: wp.ones_like(q)})
        np.testing.assert_allclose(gain.grad.numpy(), reference, atol=1e-12, rtol=0)
        replay.zero()
        np.testing.assert_array_equal(gain.grad.numpy(), 0)


def test_increment_projection(test, device):
    """A zero IBM impulse must leave the predictor and its adjoint unchanged."""
    n = 16
    rng = np.random.default_rng(77)
    field = rng.normal(scale=0.01, size=(2, n, n))
    field[0] += 0.1
    with wp.ScopedDevice(device):
        u = wp.array(field, dtype=wp.float64, requires_grad=True)
        seed = wp.array(rng.normal(size=field.shape), dtype=wp.float64)
        markers = wp.array([[5.2, 8.3]], dtype=wp.float64)
        body = wp.zeros(1, dtype=wp.vec2d)
        force = wp.zeros((1, 1), dtype=wp.float64)
        support = wp.array([40.0, 0.2, 0.4], dtype=wp.float64)
        nu = wp.array([0.02], dtype=wp.float64)
        gain = wp.zeros(1, dtype=wp.float64)
        for inlet in (False, True):
            plan = wp.ibm.PressureProjector(n, inlet=inlet)
            pred, expected = wp.empty_like(u), wp.empty_like(u)
            rhs = wp.empty((n, n), dtype=wp.float64, requires_grad=True)
            u.grad.zero_()
            with wp.Tape() as tape:
                wp.launch(wp.ibm.predict_velocity, u.shape, [u, 0.02, 0.5, int(inlet), 1], [pred])
                plan(pred, expected, rhs=rhs, phi=wp.empty_like(rhs), tape=tape)
            tape.backward(grads={expected: seed})
            reference = u.grad.numpy().copy()
            for iters in (1, 8):
                u.grad.zero_()
                with wp.Tape() as tape:
                    result, _ = wp.ibm.advance_coupled(
                        plan, u, body, markers, force, 0, support, nu, gain, 0.5, tape=tape, iters=iters
                    )
                tape.backward(grads={result: seed})
                np.testing.assert_allclose(result.numpy(), expected.numpy(), atol=1e-13, rtol=0)
                np.testing.assert_allclose(u.grad.numpy(), reference, atol=1e-12, rtol=0)


def test_projection_buffers(test, device):
    with wp.ScopedDevice(device):
        plan = wp.ibm.PressureProjector(8)
        u = wp.zeros((2, 8, 8), dtype=wp.float64)
        rhs = wp.empty((8, 8), dtype=wp.float64)
        with test.assertRaisesRegex(ValueError, "overlap"):
            plan(u, u, rhs=rhs, phi=wp.empty_like(rhs))
        with test.assertRaisesRegex(ValueError, "overlap"):
            plan.poisson(rhs, rhs)
        with wp.Tape():
            for tape in (None, wp.Tape()):
                with test.assertRaisesRegex(ValueError, "active Warp tape"):
                    plan.poisson(rhs, wp.empty_like(rhs), tape=tape)


def test_disk_control(test, device):
    plan = wp.ibm.PressureProjector(24, device=device, inlet=True)
    control = np.zeros((12, 2))
    response = simulate(plan, control, gradient=True)
    q, grad = response.positions, response.gradient
    dry = simulate(plan, control, coupled=False)
    np.testing.assert_allclose(dry.positions[:, 0], 0.0, atol=1e-14)
    test.assertGreater(abs(q[-1, 2] - dry.positions[-1, 2]), 1e-5)
    test.assertTrue(np.isfinite(q).all())
    test.assertGreater(q[-1, 0], 0.0)
    test.assertLess(abs(q[-1, 2]), 0.08)
    for axis in range(2):
        perturbation = np.zeros_like(control)
        perturbation[2, axis] = 1.0e-4
        plus = simulate(plan, control + perturbation).cost
        minus = simulate(plan, control - perturbation).cost
        test.assertGreater(abs(grad[2, axis]), 1.0e-6)
        np.testing.assert_allclose(grad[2, axis], (plus - minus) / 2.0e-4, rtol=1e-5)
    test.assertLess(simulate(plan, -0.1 * grad).cost, response.cost)


def test_cylinder_wake(test, device):
    if wp.get_device(device).is_cuda and importlib.util.find_spec("cupy") is None:
        test.skipTest("CuPy required for the CUDA FFT")
    for ur, domain, cubic in ((None, 16, False), (None, 24, True), (6.0, 16, False), (6.0, 24, True)):
        samples = []

        def capture(row, field, samples=samples):
            samples.append((row, field.numpy().copy()))

        history, velocity, markers, pressure = example_cylinder.simulate(
            device, diameter=8, duration=0.2, reduced_velocity=ur, domain=domain, cubic=cubic, on_sample=capture
        )
        np.testing.assert_array_equal(np.array([row for row, _ in samples]).T, history)
        np.testing.assert_array_equal(samples[-1][1], velocity)
        test.assertEqual(history.shape, (6, 4))
        np.testing.assert_allclose(history[0], np.arange(1, 5) * 0.05)
        np.testing.assert_allclose(np.linalg.norm(markers - [2 * domain, 4 * domain], axis=1), 4)
        u, v = velocity
        divergence = np.diff(u, axis=0) + (np.roll(v, -1, axis=1) - v)[:-1]
        test.assertLess(np.abs(divergence).max(), 1e-10)
        test.assertTrue(np.isfinite(history[[2, 3, 4, 5]]).all())
        if ur is None:
            test.assertTrue(np.isfinite(pressure).all())
            test.assertGreater(history[1].mean(), 0)
            np.testing.assert_array_equal(history[3], 0)
        else:
            test.assertIsNone(pressure)
            test.assertTrue(np.isnan(history[1]).all())
            test.assertGreater(np.abs(history[3]).max(), 0)

    # From rest, midpoint kinematics give v1 = 2*y1/dt. Reported lift
    # must balance the dry body, independently of the grid-reaction check.
    diameter, dt, ur = 8, 0.5, 6.0
    speed = example_cylinder.SPEED
    history, *_ = example_cylinder.simulate(
        device, diameter=diameter, dt=dt, duration=dt * speed / diameter, reduced_velocity=ur
    )
    y = history[3, 0] * diameter
    omega = 2 * np.pi * speed / (ur * diameter)
    mass = 10 * np.pi * diameter**2 / 4
    lift = mass * y * (2 / dt**2 + 0.02 * omega / dt + omega**2 / 2)
    test.assertGreater(abs(lift), 1e-10)
    np.testing.assert_allclose(history[2, 0] * 0.5 * speed**2 * diameter, lift, rtol=1e-10, atol=0)


def test_periodic_flow(test, device):
    if wp.get_device(device).is_cuda and importlib.util.find_spec("cupy") is None:
        test.skipTest("CuPy required for the CUDA FFT")
    with wp.ScopedDevice(device):
        initial = np.zeros((2, 32, 32))
        initial[0] = 0.1
        empty = np.empty((0, 2))
        free = example_mixer.PeriodicFlow(initial, 0, 0.015)
        free.step(empty, empty)
        np.testing.assert_allclose(free.u.numpy(), initial, atol=1e-13)
        screen = np.column_stack((np.full(16, 16.0), np.arange(8, 24) + 0.5))
        for corrections in (3, 4):
            flow = example_mixer.PeriodicFlow(initial, len(screen), 0.015, corrections)
            impulse, slip = flow.step(screen, np.zeros_like(screen))
            change = (flow.u.numpy() - initial).sum(axis=(1, 2))
            np.testing.assert_allclose(change, impulse.sum(axis=0), atol=1e-12)
            test.assertLess(change[0], 0)
            test.assertLess(np.abs(slip).max(), 0.1)
            resident = example_mixer.PeriodicFlow(initial, len(screen), 0.015, corrections)
            resident.points.assign(screen)
            resident.target.zero_()
            resident.step_device()
            for shift in (0.0, 0.25, 0.5):
                points = screen + shift
                target = np.full_like(screen, 0.01 * shift)
                resident.points.assign(points)
                resident.target.assign(target)
                resident.step_device()
                flow.step(points, target)
                test.assertTrue(resident.valid.numpy().all())
                np.testing.assert_allclose(resident.u.numpy(), flow.u.numpy(), atol=1e-12, rtol=0)
            with test.assertRaises(ValueError):
                flow.step(empty, empty)
    for baffled in (False, True):
        history, frames = example_mixer.simulate(device, baffled=baffled, steps=2)
        test.assertGreater(history[2, -1], 0)
        (u, v), points = frames[-1]
        test.assertEqual(len(points), 648 if baffled else 568)
        div = np.roll(u, -1, axis=0) - u + np.roll(v, -1, axis=1) - v
        np.testing.assert_allclose(div, 0, atol=1e-12)


def couette_error(width, volume):
    """Impulsively started Couette flow at nu*t/H^2=1/8 and U*H/nu=4."""
    h = width
    speed = 0.5 / h
    nu = 0.125
    if volume:
        n = 4 * h
        flow = _volume.PeriodicFlow(n)
        x = np.arange(n) + 0.5
        distance = np.empty((*flow.shape, 3))
        wall = np.zeros_like(distance)
        for c in range(3):
            coord = x - 0.5 * (c == 0)
            # Two slabs centered at H/2 and 5H/2, separated by fluid gaps.
            distance[..., c] = (np.abs((coord + 0.5 * h) % (2 * h) - h) - 0.5 * h)[:, None, None]
        wall[..., 1] = (speed * ((x < 1.5 * h) | (x > 3.5 * h)))[:, None, None]
        sdf = wp.array(distance, dtype=wp.vec3d)
        target = wp.array(wall, dtype=wp.vec3d)
        u = wp.zeros_like(target)
        for _ in range(h * h):
            u = flow.step(u, nu, sdf, target, 1)
        profile = u.numpy()[h : 2 * h, :, :, 1].mean(axis=(1, 2))
    else:
        n = 2 * h
        flow = example_mixer.PeriodicFlow(np.zeros((2, n, n)), 2 * n, nu)
        markers = np.column_stack([np.repeat([h // 2, 3 * h // 2], n), np.tile(np.arange(n), 2)]).astype(float)
        wall = np.zeros_like(markers)
        wall[:n, 1] = speed
        for _ in range(h * h):
            flow.step(markers, wall)
        profile = flow.u.numpy()[1, h // 2 : 3 * h // 2].mean(axis=1)
    # u_t=nu u_xx, u(0)=U, u(H)=0, u(x,0)=0. Subtract the steady linear profile.
    y = (np.arange(h) + 0.5) / h
    k = np.pi * np.arange(1, 13)[:, None]
    exact = 1 - y - np.sum(2 * np.sin(k * y) * np.exp(-k * k / 8) / k, axis=0)
    return np.sqrt(np.mean((profile / speed - exact) ** 2))


def taylor_green_error(n):
    """Periodic Navier-Stokes mode at fixed viscosity, Reynolds number and diffusion time."""
    nu = 0.08
    speed = 1.0 / n
    steps = n * n // 16
    phase = 2 * np.pi * np.arange(n) / n
    a, b = phase[:, None], phase[None, :]
    initial = speed * np.stack([np.sin(a) * np.cos(b + np.pi / n), -np.cos(a + np.pi / n) * np.sin(b)])
    flow = example_mixer.PeriodicFlow(initial, 0, nu)
    empty = np.empty((0, 2))
    for _ in range(steps):
        flow.step(empty, empty)
    exact = initial * np.exp(-2 * nu * (2 * np.pi / n) ** 2 * steps)
    return np.linalg.norm(flow.u.numpy() - exact) / np.linalg.norm(exact)


def wave_error(n):
    """Translate a periodic shear wave by L/4 with U*L/nu=40."""
    flow = _volume.PeriodicFlow(n)
    speed = 2 / n
    nu = 0.05
    steps = n * n // 8
    phase = 2 * np.pi * (np.arange(n) + 0.5) / n
    initial = np.zeros((*flow.shape, 3))
    initial[..., 0] = speed
    initial[..., 1] = speed * np.sin(phase)[:, None, None]
    u = wp.array(initial, dtype=wp.vec3d)
    distance = wp.ones_like(u)
    wall = wp.zeros_like(u)
    for _ in range(steps):
        u = flow.step(u, nu, distance, wall, 1)
    # Uniform x advection leaves all spatial dependence in the y component.
    exact = np.sin(phase - np.pi / 2) * np.exp(-nu * steps * (2 * np.pi / n) ** 2)
    field = u.numpy()[..., 1] / speed
    # Independent discrete reference for the centered predictor. It should
    # match to roundoff even when the error against the PDE is substantial.
    theta = 2 * np.pi / n
    amp = 1 - 1j * speed * np.sin(theta) - 4 * nu * np.sin(theta / 2) ** 2
    discrete = np.imag(np.exp(1j * phase) * amp**steps)
    np.testing.assert_allclose(field, np.broadcast_to(discrete[:, None, None], field.shape), atol=1e-11, rtol=0)
    return np.sqrt(np.mean((field - exact[:, None, None]) ** 2) / np.mean(exact**2))


def test_moving_boundary_balance(test, device, basis):
    """A free circular screen straddles the periodic seam in a closed momentum budget."""
    with wp.ScopedDevice(device):
        n = 32
        plan = wp.ibm.PressureProjector(n)
        theta = 2 * np.pi * np.arange(25) / 25
        points = np.array([15.23, 31.16]) + 4 * np.column_stack((np.cos(theta), np.sin(theta)))
        velocity = np.array([0.035, 0.012])
        mass = 56.0
        material = wp.array([mass, 0.0, 0.0], dtype=wp.float64)
        nu = wp.array([0.05], dtype=wp.float64)

        def integrate(steps, shift=0.0, *, differentiate=False):
            dt = 4.0 / steps
            # Fixed resistance per unit time, one explicit impulse per step.
            gain = wp.array([0.35 * dt], dtype=wp.float64)
            markers = wp.array(points + np.array([shift, 0.0]), dtype=wp.float64, requires_grad=differentiate)
            force = wp.zeros((steps, 2), dtype=wp.float64)
            q = wp.array(np.column_stack((np.zeros(2), velocity)), dtype=wp.vec2d)
            u = wp.zeros((2, n, n), dtype=wp.float64)
            tape = wp.Tape() if differentiate else None
            with tape if differentiate else nullcontext():
                for i in range(steps):
                    u, q = wp.ibm.advance_coupled(
                        plan, u, q, markers, force, i, material, nu, gain, dt, iters=1, basis=basis, tape=tape
                    )
            field = u.numpy().copy()
            state = q.numpy().copy()
            reaction = mass * (state[:, 1] - velocity)
            test.assertGreater(np.linalg.norm(reaction), 0.1)
            np.testing.assert_allclose(field.sum(axis=(1, 2)) + reaction, 0.0, atol=1e-12)
            divergence = sum(np.roll(v, -1, axis) - v for axis, v in enumerate(field))
            np.testing.assert_allclose(divergence, 0.0, atol=1e-12)
            derivative = None
            if differentiate:
                seed = wp.array([[1.0, 0.0], [0.0, 0.0]], dtype=wp.vec2d)
                tape.backward(grads={q: seed})
                derivative = markers.grad.numpy()[:, 0].sum()
            return field, state[0, 0], derivative

        coarse, _, derivative = integrate(8, differentiate=True)
        h = 1e-5
        fd = (integrate(8, h)[1] - integrate(8, -h)[1]) / (2 * h)
        test.assertGreater(abs(fd), 1e-6)
        np.testing.assert_allclose(derivative, fd, rtol=2e-6, atol=1e-11)
        medium = integrate(16)[0]
        fine = integrate(32)[0]
        test.assertLess(np.linalg.norm(medium - fine), 0.6 * np.linalg.norm(coarse - medium))


def test_analytic_flows(test, device):
    """Test actual error against analytical velocities, separately from solver residuals."""
    if device.is_cuda and importlib.util.find_spec("cupy") is None:
        test.skipTest("CUDA FFT requires CuPy")
    with wp.ScopedDevice(device):
        first, second = [taylor_green_error(n) for n in (16, 32)]
        test.assertLess(second, 1e-4)
        test.assertLess(second, 0.3 * first)
        coarse, fine = [wave_error(n) for n in (16, 24)]
        test.assertLess(fine, 0.5 * coarse)
        test.assertLess(fine, 0.025)
        for volume in (False, True):
            coarse, fine = [couette_error(h, volume) for h in (8, 12)]
            test.assertLess(fine, 0.8 * coarse)
            test.assertLess(fine, 0.01 if volume else 0.03)


def test_sensor_mask(test, device):
    """Only downstream measurements and the two body positions may enter the fit."""
    with wp.ScopedDevice(device):
        u = wp.ones((2, 32, 32), dtype=wp.float64, requires_grad=True)
        q = wp.array([[1.0, 3.0], [2.0, 4.0]], dtype=wp.vec2d, requires_grad=True)
        observed = wp.zeros((2, 5, 16), dtype=wp.float64)
        loss = wp.zeros(1, dtype=wp.float64, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(
                example_identify.mismatch, observed.shape, inputs=[u, q, observed, wp.zeros_like(q)], outputs=[loss]
            )
        tape.backward(loss=loss)
        expected = np.zeros(u.shape)
        expected[:, 22:31:2, ::2] = 2
        test.assertEqual(loss.numpy()[0], 165.0)
        np.testing.assert_array_equal(u.grad.numpy(), expected)
        np.testing.assert_array_equal(q.grad.numpy(), [[2.0, 0.0], [4.0, 0.0]])


def test_volume_mask(test, device):
    shape = (1, 1, 1)
    with wp.ScopedDevice(device):

        def field(values):
            return wp.full(shape, value=wp.vec3d(*values), dtype=wp.vec3d, requires_grad=True)

        u = field([1.0, 1.0, 1.0])
        wall = field([3.0, 3.0, 3.0])
        distance = field([-2.0, 0.0, 2.0])
        out = wp.empty_like(u)
        with wp.Tape() as tape:
            wp.launch(wp.ibm.penalize_mac3d, shape, inputs=[u, distance, wall, 1.0], outputs=[out])
        tape.backward(grads={out: wp.ones_like(out)})
        np.testing.assert_allclose(out.numpy().ravel(), [3.0, 2.0, 1.0])
        np.testing.assert_allclose(distance.grad.numpy().ravel(), [0.0, -1.5, 0.0])
        np.testing.assert_allclose(wall.grad.numpy().ravel(), [1.0, 0.5, 0.0])
        np.testing.assert_allclose(u.grad.numpy().ravel(), [0.0, 0.5, 1.0])


def test_invalid_mask(test, device):
    with wp.ScopedDevice(device):
        shape = (1, 1, 1)
        u = wp.ones(shape, dtype=wp.vec3d)
        d = wp.full(shape, value=wp.vec3d(np.nan, np.inf, -np.inf), dtype=wp.vec3d)
        wall = wp.zeros_like(u)
        out = wp.empty_like(u)
        for distance, h in ((d, 1.0), (u, 0.0), (u, -1.0), (u, np.nan), (u, np.inf)):
            wp.launch(wp.ibm.penalize_mac3d, shape, inputs=[u, distance, wall, h], outputs=[out])
            test.assertTrue(np.isnan(out.numpy()).all())


def test_modal_moments(test, device):
    """A non-cubic field checks the column reduction and all three input adjoints."""
    shape = (4, 3, 7)
    rng = np.random.default_rng(13)
    u, d, b = rng.normal(size=(3, *shape, 3))
    t = np.clip((1 - d) / 2, 0, 1)
    mask = t**2 * (3 - 2 * t)
    with wp.ScopedDevice(device):
        fields = [wp.array(a, dtype=wp.vec3d, requires_grad=True) for a in (u, d, b)]
        sums = wp.zeros(2, dtype=wp.float64, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(wp.ibm.accumulate_modal_moments_mac3d, shape[:2], inputs=[*fields, 1.0], outputs=[sums])
        tape.backward(grads={sums: wp.array([1.0, -0.5], dtype=wp.float64)})
        np.testing.assert_allclose(sums.numpy(), [np.sum(mask * b * u), np.sum(mask * b * b)], atol=1e-12)
        expected = [mask * b, -3 * t * (1 - t) * b * (u - 0.5 * b), mask * (u - b)]
        for field, grad in zip(fields, expected, strict=True):
            np.testing.assert_allclose(field.grad.numpy(), grad, atol=1e-12)


def test_free_rotor(test, device):
    if device.is_cuda and importlib.util.find_spec("cupy") is None:
        test.skipTest("3D FFT requires CuPy")
    with wp.ScopedDevice(device):

        def run(excess, **kwargs):
            return example_coast.simulate(excess, n=24, steps=8, **kwargs)

        speeds, ad, ledger = run(2.0, gradient=True, audit=True)
        np.testing.assert_allclose(ledger[:, :2], 0, atol=1e-10)
        test.assertGreaterEqual(ledger[:, 2:].min(), -1e-13)
        test.assertTrue(0 < speeds[-1] < speeds[0])
        test.assertGreater(ad, 0.0)
        fd = (run(2.0001)[0][-1] - run(1.9999)[0][-1]) / 0.0002
        np.testing.assert_allclose(ad, fd, rtol=1e-6)
        cold = run(2.0, corotate=False)[0]
        test.assertLess(cold[1], speeds[1])
        # Initially still fluid has zero incident angular momentum.
        # Reconstruct the staggered mask independently using NumPy.
        n = 24
        x, y, z = np.indices((n,) * 3, dtype=float) - n / 2
        r = n / 5
        d = np.sqrt(x**2 + (y + 0.5) ** 2 + (z + 0.5) ** 2) - r
        t = np.clip(0.5 - 0.5 * d, 0, 1)
        added = 2 * np.sum((y + 0.5) ** 2 * t * t * (3 - 2 * t))
        inertia = 2 * 8 * np.pi * r**5 / 15
        np.testing.assert_allclose(cold[1] / cold[0], inertia / (inertia + added), rtol=1e-12)
        with test.assertRaises(ValueError):
            run(0.0)


def test_volume_flow(test, device):
    if device.is_cuda and importlib.util.find_spec("cupy") is None:
        test.skipTest("3D FFT requires CuPy")
    with wp.ScopedDevice(device):
        flow = _volume.PeriodicFlow(9)
        with wp.Tape():
            with test.assertRaisesRegex(ValueError, "active Warp tape"):
                flow.project(wp.zeros(flow.shape, dtype=wp.vec3d))
        u = wp.array(np.random.default_rng(7).normal(size=(*flow.shape, 3)), dtype=wp.vec3d, requires_grad=True)
        with wp.Tape() as tape:
            v = flow.project(u, tape)
        tape.backward(grads={v: wp.clone(v)})
        np.testing.assert_allclose(u.grad.numpy(), v.numpy(), atol=1e-12)
        np.testing.assert_allclose(example_torus.divergence(v.numpy()), 0, atol=1e-12)
        predicted = wp.empty_like(v)
        wp.launch(_volume.predict, flow.shape, inputs=[v, 0.05], outputs=[predicted])
        np.testing.assert_allclose(predicted.numpy().mean((0, 1, 2)), u.numpy().mean((0, 1, 2)), atol=1e-12)
        # Centered advection does zero instantaneous work for a solenoidal
        # field. This identity applies to the spatial operator, not Euler time stepping.
        wp.launch(_volume.predict, flow.shape, inputs=[v, 0.0], outputs=[predicted])
        velocity = v.numpy()
        test.assertLess(abs(np.sum(velocity * (predicted.numpy() - velocity))), 1e-11)
        # A transverse Fourier mode diffuses with zero convective flux.
        shear = np.zeros((*flow.shape, 3))
        shear[..., 0] = np.sin(2 * np.pi * np.arange(9) / 9)
        field = wp.array(shear, dtype=wp.vec3d)
        wp.launch(_volume.predict, flow.shape, inputs=[field, 0.05], outputs=[predicted])
        np.testing.assert_allclose(predicted.numpy(), shear * (1 - 0.2 * np.sin(np.pi / 9) ** 2), atol=1e-12)
        single = example_torus.simulate(n=24, steps=4, corrections=1)
        corrected = example_torus.simulate(n=24, steps=4, corrections=3)
        test.assertLess(example_torus.wall_residual(corrected)[1], example_torus.wall_residual(single)[1])
        with test.assertRaises(RuntimeError):
            example_spin.identify(1.0, iterations=1)
        _, ad, _ = example_spin.measure(0.08, n=24, steps=6, gradient=True)
        plus, minus = [example_spin.measure(0.08 + h, n=24, steps=6)[0] for h in (1e-6, -1e-6)]
        test.assertGreater(ad, 1e-4)
        np.testing.assert_allclose(ad, (plus - minus) / 2e-6, rtol=1e-6)


class TestIBM(unittest.TestCase):
    def test_support_screen(self):
        # Equal amplitudes and frequencies do not imply regular periods.
        row = {"cycles": 9, "period_cv": 0.01, "amplitude": 0.1, "frequency": 0.15}
        check = example_support.assess_windows
        self.assertTrue(check([row, row], example_support.LIMITS)["passed"])
        irregular = {**row, "period_cv": 0.08}
        self.assertFalse(check([row, irregular], example_support.LIMITS)["passed"])
        with self.assertRaises(ValueError):
            example_support.assess(np.zeros((10, 5)), [1.0, 1.0])

    def test_support_bounds(self):
        x = example_support.projected(np.zeros(2), 0.1, np.array([1.0, -1.0]))
        np.testing.assert_allclose(np.exp(x), [0.9, 1.1])
        with self.assertRaises(ValueError):
            example_support.projected(x, 0.1, np.array([np.nan, 0.0]))

    def test_strip_momentum(self):
        # A uniform acceleration balances a constant pressure gradient.
        before = np.zeros((2, 12, 10))
        after = before.copy()
        after[0] = 0.125
        pressure = np.broadcast_to(-0.25 * np.arange(12)[:, None], (12, 10))
        force = example_cylinder.momentum_force
        np.testing.assert_allclose(force(before, after, pressure, 0.01, 0.5, 2, 9), 0)
        after[:, 5, 3] += [0.125, -0.25]
        for left, right in ((2, 9), (4, 7)):
            np.testing.assert_allclose(force(before, after, pressure, 0.01, 0.5, left, right), [-0.25, 0.5])
        with self.assertRaises(ValueError):
            force(before, after, pressure, 0.01, 0.5, 0, 9)

    def test_cylinder_parameters(self):
        for args in ({"domain": 8}, {"corrections": 0}, {"diameter": 8.5}):
            with self.assertRaises(ValueError):
                example_cylinder.simulate(**args)

    def test_frequency(self):
        t = np.arange(0, 60, 0.05)
        self.assertAlmostEqual(example_cylinder.peak_frequency(t, 3 + np.sin(t * np.pi / 3)), 1 / 6)
        with self.assertRaises(ValueError):
            example_cylinder.peak_frequency(t, np.ones_like(t))
        with self.assertRaises(ValueError):
            example_cylinder.peak_frequency(t[::-1], t)

    def test_foil_phase(self):
        for lag in (0, np.pi / 2):
            shift = lag * example_tandem.PERIOD / (2 * np.pi)
            front = example_tandem.motion(100, 0)
            rear = example_tandem.motion(100 + shift, 1, lag)
            np.testing.assert_allclose(rear[:, 1:], front[:, 1:], atol=1e-12)
            self.assertAlmostEqual(rear[0, 0] - front[0, 0], 2.5 * example_tandem.CHORD)

    def test_grid(self):
        with self.assertRaises(ValueError):
            wp.ibm.make_grid_2d(spacing=(1.0, 0.0))
        with self.assertRaises(ValueError):
            wp.ibm.make_grid_2d(origin=(np.inf, 0.0))


devices = get_test_devices()
for inlet in (False, True):
    boundary = "inlet" if inlet else "periodic"
    add_function_test(
        TestIBM, f"test_fft_reuse_{boundary}", test_fft_reuse, devices=get_cuda_test_devices(), inlet=inlet
    )
    add_function_test(
        TestIBM, f"test_fft_streams_{boundary}", test_fft_streams, devices=get_cuda_test_devices(), inlet=inlet
    )
add_function_test(TestIBM, "test_periodic_flow", test_periodic_flow, devices=devices)
add_function_test(TestIBM, "test_cylinder_wake", test_cylinder_wake, devices=devices)
for basis in ("linear", "catmull_rom", "peskin4"):
    add_function_test(
        TestIBM, f"test_moving_boundary_balance_{basis}", test_moving_boundary_balance, devices=devices, basis=basis
    )
add_function_test(TestIBM, "test_disk_control", test_disk_control, devices=devices)
add_function_test(TestIBM, "test_correction_gains", test_correction_gains, devices=devices)
add_function_test(TestIBM, "test_increment_projection", test_increment_projection, devices=devices)
add_function_test(TestIBM, "test_projection_buffers", test_projection_buffers, devices=devices)
for backend in ("warp", "fft"):
    add_function_test(TestIBM, f"test_projection_{backend}", test_pressure_projection, devices=devices, backend=backend)
add_function_test(TestIBM, "test_rigid_reaction", test_rigid_reaction, devices=devices)
add_function_test(TestIBM, "test_circle_equivalence", test_circle_equivalence, devices=devices)
add_function_test(TestIBM, "test_ellipse_sensitivities", test_ellipse_sensitivities, devices=devices)

add_function_test(TestIBM, "test_analytic_flows", test_analytic_flows, devices=devices)
add_function_test(TestIBM, "test_sensor_mask", test_sensor_mask, devices=devices)
add_function_test(TestIBM, "test_volume_mask", test_volume_mask, devices=devices)
add_function_test(TestIBM, "test_invalid_mask", test_invalid_mask, devices=devices)
add_function_test(TestIBM, "test_modal_moments", test_modal_moments, devices=devices)
add_function_test(TestIBM, "test_free_rotor", test_free_rotor, devices=devices)
add_function_test(TestIBM, "test_volume_flow", test_volume_flow, devices=devices)
add_function_test(TestIBM, "test_staggered", test_staggered, devices=devices)
add_function_test(TestIBM, "test_transfer_bases", test_transfer_bases, devices=devices)
add_function_test(TestIBM, "test_peskin_weights", test_peskin_weights, devices=devices)
add_function_test(TestIBM, "test_peskin_coupling", test_correction_gains, devices=devices, basis="peskin4")
add_function_test(TestIBM, "test_power", test_power, devices=devices)
add_function_test(TestIBM, "test_invalid_stencil", test_invalid_stencil, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
