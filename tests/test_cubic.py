"""Cubic transfer, moving rigid geometry and discrete sensitivities."""

import numpy as np
import pytest
import warp as wp

from examples.refinement import smooth
from warp_fsi import Solver, ibm


def test_refinement(device):
    errors = np.array(
        [[smooth(n, s, device) for n in (16, 32, 64, 128)] for s in ("linear", "cubic")]
    )
    order = -np.diff(np.log2(errors))
    np.testing.assert_allclose(order[0, -2:], 2, atol=0.12)
    np.testing.assert_allclose(order[1, -2:], 3, atol=0.25)
    assert errors[1, -1] < errors[0, -1] / 30


def test_moving_boundary(device):
    rng = np.random.default_rng(41)
    field = rng.normal(size=(2, 20, 16))
    offsets = np.array([[0.0, 0.0], [1.0, 0.3], [-0.7, 0.1], [0.2, -0.4]])
    probe = rng.normal(size=field.shape)
    seed = np.array([0.8, -0.5, 0.9])
    pose = np.array([8.0, 0.0, 0.34])
    twist = np.array([0.2, -0.14, 0.17])

    def run(p, v):
        def array(a, dtype=wp.float64):
            return wp.array(a, dtype=dtype, requires_grad=True)

        with wp.ScopedDevice(device):
            x = array(p[None], wp.vec3d)
            velocity = array(v[None], wp.vec3d)
            local = array(offsets)
            u = array(field)
            points, target, values, impulse = [wp.empty_like(local) for _ in range(4)]
            gain = array([0.4])
            delta = wp.zeros_like(u)
            reaction = array(np.zeros(3))
            valid = wp.empty(local.shape, dtype=wp.int32)
            grid = ibm.grid2d()
            with wp.Tape() as tape:
                wp.launch(
                    ibm.rigid_markers,
                    len(offsets),
                    inputs=[local, x, velocity],
                    outputs=[points, target],
                )
                wp.launch(
                    ibm.gather_cubic_mac2d,
                    local.shape,
                    inputs=[u, points, grid],
                    outputs=[values],
                )
                wp.launch(
                    ibm.direct_forcing,
                    local.shape,
                    inputs=[values, target, gain],
                    outputs=[impulse],
                )
                wp.launch(
                    ibm.scatter_add_cubic_mac2d,
                    local.shape,
                    inputs=[points, impulse, grid],
                    outputs=[delta, valid],
                )
                wp.launch(
                    ibm.rigid_reaction,
                    len(offsets),
                    inputs=[points, x, impulse],
                    outputs=[reaction],
                )
            assert valid.numpy().all()
            d, r = delta.numpy().copy(), reaction.numpy().copy()
            np.testing.assert_allclose(d.sum(axis=(1, 2)) + r[:2], 0, atol=2e-13)
            assert np.vdot(field, d) == pytest.approx(
                np.vdot(values.numpy(), impulse.numpy()), abs=2e-13
            )
            assert np.vdot(v, r) == pytest.approx(
                -np.vdot(target.numpy(), impulse.numpy()), abs=2e-13
            )
            tape.backward(grads={delta: array(probe), reaction: array(seed)})
            np.testing.assert_array_equal(delta.numpy(), d)
            np.testing.assert_array_equal(reaction.numpy(), r)
            return np.vdot(d, probe) + np.dot(r, seed), np.r_[
                x.grad.numpy()[0], velocity.grad.numpy()[0]
            ]

    _, grad = run(pose, twist)
    for g, direction in zip(grad, np.eye(6) * 1e-6):
        dp, dv = direction[:3], direction[3:]
        fd = (run(pose + dp, twist + dv)[0] - run(pose - dp, twist - dv)[0]) / 2e-6
        assert g == pytest.approx(fd, abs=4e-6, rel=1e-5)


def test_support(device):
    with wp.ScopedDevice(device):
        pts = wp.array(
            [[1.2, 0.0], [1.5, 0.0], [6.0, 0.2], [np.nan, 0.0]], dtype=wp.float64
        )
        u = wp.ones((2, 8, 8), dtype=wp.float64)
        out = wp.empty_like(pts)
        delta = wp.zeros_like(u)
        valid = wp.empty(pts.shape, dtype=wp.int32)
        grid = ibm.grid2d()
        wp.launch(
            ibm.gather_cubic_mac2d, pts.shape, inputs=[u, pts, grid], outputs=[out]
        )
        wp.launch(
            ibm.scatter_add_cubic_mac2d,
            pts.shape,
            inputs=[pts, out, grid],
            outputs=[delta, valid],
        )
        expected = np.array([[1, 0], [1, 1], [0, 1], [0, 0]])
        np.testing.assert_array_equal(valid.numpy(), expected)
        np.testing.assert_array_equal(np.isfinite(out.numpy()), expected)
        np.testing.assert_allclose(delta.numpy().sum(axis=(1, 2)), [2, 2], atol=1e-13)


def test_restart_and_gradient(device, tmp_path):
    opts = dict(device=device, n=32, mode="coupled", initial=(0.23, 0.01), inlet=True)
    s = Solver(**opts, interpolation="cubic")
    actions = 0.1 * np.sin(np.arange(16))
    direction = np.cos(np.arange(16))

    def cost(t):
        s.reset()
        return s.rollout(actions + t * direction)[1]

    state, _, grad = s.rollout(actions, gradient=True, checkpoint_interval=4)
    assert grad @ direction == pytest.approx(
        (cost(1e-5) - cost(-1e-5)) / 2e-5, rel=2e-6
    )
    s.reset()
    s.rollout(actions[:7])
    path = tmp_path / "cubic.npz"
    s.save(path)
    with pytest.raises(ValueError, match="Incompatible"):
        Solver(**opts).load(path)
    s.reset()
    s.load(path)
    final, _, _ = s.rollout(actions[7:])
    assert final.y == pytest.approx(state.y, abs=1e-13)
