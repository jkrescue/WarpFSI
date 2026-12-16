"""Public time step, discrete pressure boundary conditions and buffer contracts."""

from contextlib import nullcontext

import numpy as np
import pytest
import warp as wp

from examples.compose import trajectory
from warp_fsi import Solver, flow


@pytest.mark.parametrize("inlet", [False, True])
def test_external_trajectory(device, inlet):
    actions = np.array([0.1, -0.2, 0.05])
    stream = wp.Stream(device) if wp.get_device(device).is_cuda else None
    with wp.ScopedStream(stream) if stream else nullcontext():
        q, u, cost, g = trajectory(actions, device=device, inlet=inlet)
    ref = Solver(
        device=device, mode="coupled", n=32, iters=1, inlet=inlet, initial=(0.13, 0.01)
    )
    state, value, grad = ref.rollout(actions, gradient=True)
    np.testing.assert_allclose(q, [state.y, state.velocity], atol=1e-13, rtol=0)
    np.testing.assert_allclose(u, ref.u.numpy(), atol=1e-13, rtol=0)
    assert cost == pytest.approx(value, abs=1e-13)
    np.testing.assert_allclose(g, grad, atol=1e-13, rtol=0)
    for j, d in enumerate(np.eye(len(actions)) * 1e-5):
        plus = trajectory(actions + d, device=device, inlet=inlet)[2]
        minus = trajectory(actions - d, device=device, inlet=inlet)[2]
        assert abs(g[j]) > 1e-6
        assert g[j] == pytest.approx((plus - minus) / 2e-5, rel=1e-7)


@pytest.mark.parametrize("inlet", [False, True])
def test_pressure_stages(device, inlet):
    n = 17
    a = np.random.default_rng(15).normal(size=(2, n, n))
    with wp.ScopedDevice(device):
        op = flow.Projector(n, inlet=inlet)
        u = wp.array(a, dtype=wp.float64)
        rhs = wp.empty((n, n), dtype=wp.float64)
        phi = wp.empty_like(rhs)
        out = wp.empty_like(u)
        wp.launch(flow.divergence, rhs.shape, inputs=[u, int(inlet)], outputs=[rhs])
        op.poisson(rhs, phi)
        wp.launch(flow.correct, u.shape, inputs=[u, phi, int(inlet)], outputs=[out])
        v = out.numpy()
        dx = np.roll(v[0], -1, axis=0) - v[0]
        if inlet:
            exit_face = wp.empty(n, dtype=wp.float64)
            wp.launch(flow.outlet_velocity, n, inputs=[u, phi], outputs=[exit_face])
            dx[-1] = exit_face.numpy() - v[0, -1]
            np.testing.assert_array_equal(a[0, 0], v[0, 0])
        else:
            assert abs(phi.numpy().mean()) < 1e-13
        np.testing.assert_allclose(dx + np.roll(v[1], -1, axis=1) - v[1], 0, atol=1e-13)


def test_pressure_buffers(device):
    with wp.ScopedDevice(device):
        op = flow.Projector(8)
        rhs = wp.ones((8, 8), dtype=wp.float64)
        phi = wp.empty_like(rhs)
        op.poisson(rhs, phi)
        np.testing.assert_array_equal(phi.numpy(), 0)
        with pytest.raises(ValueError, match="overlap"):
            op.poisson(rhs, rhs)
        with pytest.raises(ValueError, match="contiguous"):
            op.poisson(rhs, wp.empty((8, 8), dtype=wp.float32))
        with pytest.raises(ValueError, match="tape"):
            op.poisson(rhs, wp.empty_like(rhs, requires_grad=True))


@pytest.mark.parametrize("inlet", [False, True])
def test_pressure_loss(device, inlet):
    """Pressure may itself enter an external objective."""
    n = 12
    r, b = np.random.default_rng(57).normal(size=(2, n, n))
    with wp.ScopedDevice(device):
        op = flow.Projector(n, inlet=inlet)
        rhs = wp.array(r, dtype=wp.float64, requires_grad=True)
        phi = wp.empty_like(rhs)
        seed = wp.array(b, dtype=wp.float64)
        with wp.Tape() as tape:
            op.poisson(rhs, phi, tape=tape)
        for _ in range(2):
            tape.zero()
            tape.backward(grads={phi: seed})
            assert np.vdot(r, rhs.grad.numpy()) == pytest.approx(
                np.vdot(phi.numpy(), b), abs=1e-11
            )
