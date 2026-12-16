"""Discrete invariants, outlet sensitivities and restart compatibility."""

import numpy as np
import pytest
import warp as wp

from warp_fsi import Solver
from warp_fsi import _kernels as K


@pytest.mark.parametrize("n", [31, 32])
def test_periodic_flux(device, n):
    s = Solver(device=device, n=n, mode="fluid", advection="conservative")
    s.reset(field=np.random.default_rng(175).normal(size=(2, n, n)))
    with s._scope():
        pred = wp.empty_like(s.u)
        wp.launch(K.predict, s.u.shape, inputs=[s.u, 0.0, 1.0, 0, 1], outputs=[pred])
        u = s.u.numpy()
        delta = pred.numpy() - u
    # Spatial operator only. Forward Euler has a separate O(dt^2) energy term.
    np.testing.assert_allclose(delta.sum(axis=(1, 2)), 0, atol=2e-12)
    assert abs(np.vdot(delta, u)) < 2e-12


def test_flux_loads(device):
    from examples.loads import check

    result = check(device, n=64, diameter=8, steps=180, advection="conservative")
    assert result["ibm"] > 0
    assert max(result["relative_errors"]) < 1e-10


@pytest.mark.parametrize("inlet", [False, True])
def test_flux_derivative(device, inlet):
    s = Solver(
        device=device,
        n=24,
        mode="coupled",
        diameter=6,
        inlet=inlet,
        marker_spacing=1.0,
        marker_phase=0.3,
        advection="conservative",
        initial=(0.17, 0.02),
    )
    a = np.linspace(0.02, 0.13, 30)
    direction = np.cos(np.arange(a.size) * 0.11)
    _, _, g = s.rollout(a, gradient=True, checkpoint_interval=7)

    def objective(h):
        s.reset()
        return s.rollout(a + h * direction)[1]

    fd = (objective(1.0e-5) - objective(-1.0e-5)) / 2.0e-5
    assert abs(fd) > 1e-5
    assert g @ direction == pytest.approx(fd, rel=2e-6)


def test_discretization_restart(device, tmp_path):
    cfg = dict(
        device=device, n=32, mode="fixed", advection="conservative", marker_spacing=1.0
    )
    s = Solver(**cfg)
    s.step()
    path = tmp_path / "flux.npz"
    s.save(path)
    clone = Solver(**cfg)
    clone.load(path)
    s.step()
    clone.step()
    np.testing.assert_allclose(clone.u.numpy(), s.u.numpy(), atol=1e-12)
    for change in (
        dict(marker_phase=0.5),
        dict(marker_spacing=1.5),
        dict(advection="advective"),
    ):
        with pytest.raises(ValueError, match="Incompatible"):
            Solver(**(cfg | change)).load(path)


@pytest.mark.parametrize(
    "bad",
    [
        dict(marker_phase=1.0),
        dict(marker_spacing=0),
        dict(marker_spacing=float("nan")),
        dict(advection="unknown"),
    ],
)
def test_invalid_scheme(bad):
    with pytest.raises(ValueError):
        Solver(device="cpu", **bad)


def test_flux_decay(device):
    from examples.vortex import decay

    a, b = (decay(n, device, "conservative") for n in (32, 64))
    assert b < 4e-5 and 3.9 < a / b < 4.1


def test_marker_rotation(device):
    s = Solver(device=device, n=48, diameter=12, marker_spacing=1.25, marker_phase=0.5)
    assert s.count == 30
    theta = np.pi / s.count
    points = s.markers.numpy() - 24
    np.testing.assert_allclose(
        points[0], 6 * np.array([np.cos(theta), np.sin(theta)]), atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 6, atol=1e-12)


def test_outlet_adjoint(device):
    # Probe the last two columns directly; a body-only objective is insensitive
    # to some outlet velocity components on short trajectories.
    s = Solver(n=25, device=device, mode="fluid", inlet=True, advection="conservative")
    rng = np.random.default_rng(40)
    values, direction, weights = rng.normal(scale=0.1, size=(3, 2, 25, 25))
    weights[:, :-2] = 0
    with s._scope():

        def predict(field, grad=False):
            x = wp.array(field, dtype=wp.float64, requires_grad=grad)
            y = wp.empty_like(x, requires_grad=grad)
            wp.launch(K.predict, x.shape, inputs=[x, s.nu, s.dt, 1, 1], outputs=[y])
            return x, y

        tape = wp.Tape()
        with tape:
            x, y = predict(values, True)
        tape.backward(grads={y: wp.array(weights, dtype=wp.float64)})
        adjoint = np.vdot(direction, x.grad.numpy())
        eps = 1.0e-5
        plus = predict(values + eps * direction)[1].numpy().copy()
        minus = predict(values - eps * direction)[1].numpy().copy()
        fd = np.vdot(weights, plus - minus) / (2 * eps)
    assert abs(fd) > 1e-5
    assert adjoint == pytest.approx(fd, rel=1e-8)


def test_discretization_archive():
    import json
    from pathlib import Path

    from examples.review import discretization

    root = Path(__file__).resolve().parents[1] / "results"
    with (
        np.load(root / "v05/traces.npz") as traces,
        np.load(root / "validation/traces.npz") as base,
    ):
        values = discretization(traces)
        for name in ("dense", "medium", "rotated", "more", "flux", "flux16", "free"):
            old = {"free": "free", "flux16": "wide"}.get(name, "coarse")
            np.testing.assert_allclose(traces[name]["t"], base[old]["t"])
            assert traces[name]["div"].max() < 1e-10
        assert values["more"]["slip"] < base["coarse"]["slip"][-1]
        assert abs(values["flux"]["cd"] / 1.57 - 1) < abs(
            base["coarse"]["cd"][-1] / 1.57 - 1
        )
        assert values["free"]["frequency"] > 0
    load = json.loads((root / "v05/loads.json").read_text())
    np.testing.assert_allclose(load["balance"], load["ibm"], rtol=1e-10, atol=0)
