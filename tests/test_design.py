import numpy as np
import pytest
import warp as wp

from examples.design import identify
from warp_fsi import Solver, coupled_step, flow, structure


@wp.kernel
def sample(u: flow.Field, out: structure.Vector):
    out[0] = u[0, 0, 4]


@pytest.mark.parametrize("scheme", [0, 1])
def test_shear_viscosity(device, scheme):
    # Periodic shear has no advection. The discrete Laplacian is diagonal here.
    n = 16
    initial = np.zeros((2, n, n))
    initial[0] = np.sin(np.arange(n) * 2 * np.pi / n)
    with wp.ScopedDevice(device):
        u = wp.array(initial, dtype=wp.float64)
        nu = wp.array([0.03], dtype=wp.float64, requires_grad=True)
        loss = wp.zeros(1, dtype=wp.float64, requires_grad=True)
        with wp.Tape() as tape:
            for _ in range(8):
                out = wp.empty_like(u, requires_grad=True)
                wp.launch(
                    flow.predict_viscosity,
                    u.shape,
                    inputs=[u, nu, 0.5, 0, scheme],
                    outputs=[out],
                )
                u = out
            wp.launch(sample, 1, inputs=[u], outputs=[loss])
        tape.backward(loss=loss)
        a = -2 * np.sin(np.pi / n) ** 2
        assert loss.numpy()[0] == pytest.approx((1 + 0.03 * a) ** 8, abs=1e-12)
        assert nu.grad.numpy()[0] == pytest.approx(
            8 * a * (1 + 0.03 * a) ** 7, abs=1e-12
        )


def test_solid_sensitivity(device):
    with wp.ScopedDevice(device):
        p = wp.array([2.0, 0.1, 0.7], dtype=wp.float64, requires_grad=True)
        q = wp.array([[1.0, 0.0]], dtype=wp.vec2d)
        out = wp.empty_like(q, requires_grad=True)
        f = wp.zeros((1, 1), dtype=wp.float64)
        loss = wp.zeros(1, dtype=wp.float64, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(
                structure.advance_material, 1, inputs=[q, f, 0, p, 0.5], outputs=[out]
            )
            wp.launch(structure.displacement_cost, 1, inputs=[out, 0.5], outputs=[loss])
        tape.backward(loss=loss)
        h = 0.25
        den = 2.0 + h * 0.1 + h * h * 0.7
        y = 1.0 - 0.5 * h * 0.7 / den
        expected = 0.5 * h * y * np.array([0.7, 0.7 * h, -(2.0 + h * 0.1)]) / den**2
        np.testing.assert_allclose(p.grad.numpy(), expected, atol=1e-12)


@pytest.mark.parametrize(
    "axes,backend", [("y", "warp"), ("xy", "fft"), ("xyr", "warp")]
)
def test_material_gradient(device, axes, backend):
    dim = len(axes)
    init = np.array([[0.15, 0.01], [-0.2, -0.01], [0.18, 0.016]])[:dim]
    params = [48.0, 0.2, 0.8] + ([240.0, 0.35, 1.1] if dim == 3 else []) + [0.02]
    a = np.random.default_rng(17).normal(size=(8, dim)) * 0.1

    def reference(x):
        s = Solver(
            mode="coupled",
            device=device,
            n=32,
            axes=axes,
            inlet=True,
            interpolation="cubic",
            advection="conservative",
            initial=init[0] if dim == 1 else init,
            mass=x[0],
            damping=x[1],
            stiffness=x[2],
            reynolds=0.8 / x[-1],
            **(
                dict(inertia=x[3], angular_damping=x[4], torsion=x[5])
                if dim == 3
                else {}
            ),
        )
        return s

    with wp.ScopedDevice(device):
        s = reference(params)
        u, q = s.u, s.q
        p = wp.array(params[:-1], dtype=wp.float64, requires_grad=True)
        nu = wp.array(params[-1:], dtype=wp.float64, requires_grad=True)
        gain = wp.empty(1, dtype=wp.float64, requires_grad=True)
        f = wp.array(a, dtype=wp.float64, requires_grad=True)
        plan = flow.Projector(32, inlet=True, backend=backend)
        loss = wp.zeros(1, dtype=wp.float64, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(
                structure.coupling_gain,
                1,
                inputs=[p, 0.5, 4.0, s.count],
                outputs=[gain],
            )
            for i in range(len(a)):
                u, q = coupled_step(
                    plan, u, q, s.markers, f, i, p, nu, gain, 0.5, tape=tape
                )
                wp.launch(
                    structure.displacement_cost, dim, inputs=[q, 0.5], outputs=[loss]
                )
        tape.backward(loss=loss)
        actions = a.ravel() if dim == 1 else a
        _, cost, grad = s.rollout(actions, gradient=True)
        np.testing.assert_allclose(u.numpy(), s.u.numpy(), atol=1e-11)
        np.testing.assert_allclose(q.numpy(), s.q.numpy(), atol=1e-11)
        np.testing.assert_allclose(f.grad.numpy().ravel(), grad.ravel(), atol=1e-10)
        assert loss.numpy()[0] == pytest.approx(cost, abs=1e-12)
        for j, ad in enumerate(np.r_[p.grad.numpy(), nu.grad.numpy()]):
            h = params[j] * 1.0e-4
            d = np.eye(len(params))[j] * h
            fd = (
                reference(params + d).rollout(actions)[1]
                - reference(params - d).rollout(actions)[1]
            ) / (2 * h)
            assert abs(fd) > 1e-9
            assert ad == pytest.approx(fd, rel=2e-5, abs=1e-9)
        with pytest.raises(ValueError):
            coupled_step(plan, u, q, s.markers, f, len(a), p, nu, gain, 0.5)


def test_identification(device):
    result = identify(device)
    np.testing.assert_allclose(result["estimate"], result["truth"], rtol=1e-5)
    assert np.all(np.diff(result["loss"]) < 0)
    assert result["loss"][-1] < 1e-12
