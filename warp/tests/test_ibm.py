# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import warp as wp
import warp.ibm
from warp.examples.ibm.example_shape import evaluate
from warp.tests.unittest_utils import add_function_test, get_test_devices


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


class TestIBM(unittest.TestCase):
    def test_grid(self):
        with self.assertRaises(ValueError):
            wp.ibm.make_grid_2d(spacing=(1.0, 0.0))
        with self.assertRaises(ValueError):
            wp.ibm.make_grid_2d(origin=(np.inf, 0.0))


devices = get_test_devices()
add_function_test(TestIBM, "test_rigid_reaction", test_rigid_reaction, devices=devices)
add_function_test(TestIBM, "test_circle_equivalence", test_circle_equivalence, devices=devices)
add_function_test(TestIBM, "test_ellipse_sensitivities", test_ellipse_sensitivities, devices=devices)

add_function_test(TestIBM, "test_staggered", test_staggered, devices=devices)
add_function_test(TestIBM, "test_power", test_power, devices=devices)
add_function_test(TestIBM, "test_invalid_stencil", test_invalid_stencil, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
