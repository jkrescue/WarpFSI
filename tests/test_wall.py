"""Independent no-slip probes and signed velocity components."""

import numpy as np
import pytest
import warp as wp

from warp_fsi import Solver, ibm


def test_slip_adjoint(device):
    angles = np.array([0.0, np.pi / 2, -0.38])
    n = np.column_stack([np.cos(angles), np.sin(angles)])
    tangent = np.column_stack([-n[:, 1], n[:, 0]])
    velocity, target, seed = np.random.default_rng(127).normal(size=(3, len(n), 2))
    with wp.ScopedDevice(device):
        u, w, normals = [
            wp.array(x, dtype=wp.float64, requires_grad=True)
            for x in (velocity, target, n)
        ]
        out = wp.empty_like(u)
        with wp.Tape() as tape:
            wp.launch(
                ibm.slip_components, len(n), inputs=[u, w, normals], outputs=[out]
            )
        tape.backward(grads={out: wp.array(seed, dtype=wp.float64)})
        diff = velocity - target
        expected = np.column_stack([(diff * n).sum(1), (diff * tangent).sum(1)])
        np.testing.assert_allclose(out.numpy(), expected, atol=1e-14)
        grad = seed[:, 0, None] * n + seed[:, 1, None] * tangent
        np.testing.assert_allclose(u.grad.numpy(), grad, atol=1e-14)
        np.testing.assert_allclose(w.grad.numpy(), -grad, atol=1e-14)


@pytest.mark.parametrize("interpolation", ["linear", "cubic"])
def test_displaced_circle(device, interpolation):
    s = Solver(
        n=32,
        diameter=8,
        mode="coupled",
        device=device,
        interpolation=interpolation,
        initial=(0.3, 0.02),
    )
    # Exact shear u=(a+b*y,0) on x faces, away from the periodic seam.
    u = np.zeros((2, 32, 32))
    u[0] = 0.1 + 0.003 * (np.arange(32) + 0.5 - 16)
    s.reset(field=u)
    before = s.u.numpy().copy()
    result = s.wall_slip(97)
    a = 0.1 + 0.003 * 0.3
    b = 0.003 * 4
    v = 0.02
    # Normal component a*cos + b*sin*cos - v*sin.
    assert result["normal"] == pytest.approx(
        np.sqrt((a * a + v * v) / 2 + b * b / 8) / 0.1, abs=1e-12
    )
    assert result["total"] == pytest.approx(
        np.sqrt(a * a + v * v + b * b / 2) / 0.1, abs=1e-12
    )
    assert result["total"] == pytest.approx(
        np.hypot(result["normal"], result["tangential"])
    )
    np.testing.assert_array_equal(before, s.u.numpy())
    assert s.state.step == 0
    with pytest.raises(ValueError, match="samples"):
        s.wall_slip(0)


@pytest.mark.parametrize("mode", ["fixed", "prescribed", "coupled"])
def test_matching_probe_locations(device, mode):
    s = Solver(device=device, n=32, mode=mode, interpolation="cubic", inlet=True)
    s.rollout(np.full(12, 0.015 if mode != "fixed" else 0.0))
    key = "state_slip" if mode == "coupled" else "slip"
    assert s.wall_slip(s.count)["total"] == pytest.approx(
        s.diagnostics()[key], abs=2e-13
    )
    assert s.wall_slip(512)["total"] == pytest.approx(
        s.wall_slip(1024)["total"], abs=2e-6
    )


def test_inset_diagnostic(device):
    from examples.wake import trace

    args = dict(device=device, n=48, diameter=6, periods=1, interpolation="cubic")
    with pytest.raises(ValueError, match="Inset"):
        next(trace(**args, inset=0.25))
    row = next(trace(**args, wall_samples=512, inset=0.25))
    assert row["wall_slip"]["total"] > row["slip"]
