import numpy as np
import pytest

from warp_fsi import Solver


@pytest.mark.parametrize(
    "mode,inlet",
    [
        ("fluid", True),
        ("fixed", False),
        ("prescribed", True),
        ("coupled", True),
        ("coupled", False),
        ("oscillator", False),
    ],
)
def test_transfer(device, tmp_path, mode, inlet):
    config = dict(n=32, mode=mode, inlet=inlet)
    s = Solver(device=device, **config)
    actions = np.zeros(7) if mode in ("fixed", "fluid") else np.linspace(-0.02, 0.01, 7)
    s.rollout(actions)
    path = tmp_path / "snapshot.npz"
    s.save(path)
    with pytest.raises(FileExistsError):
        s.save(path)
    t = Solver(device="cpu", **config)
    assert t.load(path) == s.state
    assert t.diagnostics() == pytest.approx(s.diagnostics(), abs=1e-12)
    for obj in (s, t):
        obj.rollout(actions[::-1].copy())
    np.testing.assert_allclose(
        [t.state.y, t.state.velocity], [s.state.y, s.state.velocity], atol=1e-12
    )
    if s.u is not None:
        np.testing.assert_allclose(t.u.numpy(), s.u.numpy(), atol=1e-12)


def test_corruption(tmp_path, device):
    p = tmp_path / "state.npz"
    s = Solver(n=32, device=device)
    s.save(p)
    with pytest.raises(ValueError):
        Solver(n=48, device=device).load(p)
    with np.load(p) as z:
        fields = dict(z)
    fields["u"][1, 3, 2] = np.nan
    np.savez(p, **fields)
    s.step()
    before = s.u.numpy().copy()
    with pytest.raises(ValueError):
        s.load(p)
    np.testing.assert_equal(s.u.numpy(), before)


@pytest.mark.parametrize(
    "mode,inlet", [("coupled", True), ("coupled", False), ("oscillator", False)]
)
def test_replay_gradient(device, mode, inlet):
    m = Solver(n=32, device=device, mode=mode, inlet=inlet, initial=(0.31, 0.02))
    a = np.sin(np.arange(23)) * 0.12

    def evaluate(interval):
        m.reset()
        m.step(0.02)
        state, j, g = m.rollout(a, gradient=True, checkpoint_interval=interval)
        return np.r_[state.y, state.velocity, j, g, list(m.diagnostics().values())]

    ref = evaluate(None)
    for interval in (1, 5, 30):
        np.testing.assert_allclose(evaluate(interval), ref, rtol=1e-9, atol=1e-11)
    with pytest.raises(ValueError):
        m.rollout(a, checkpoint_interval=0, gradient=True)


def test_env(tmp_path, device, monkeypatch):
    pytest.importorskip("hydrogym")
    from warp_fsi.hydro import make_env

    e = make_env(n=32, device=device, inlet=True, substeps=3, horizon=2)
    e.reset()
    x = e.step([0.2])
    assert not x[3]
    path = tmp_path / "step.npz"
    e.save(path)
    y = e.step([-0.1])
    assert y[3]
    e.reset()
    np.testing.assert_allclose(e.load(path), x[0])
    z = e.step([-0.1])
    np.testing.assert_allclose(z[0], y[0], atol=1e-12)
    assert z[1] == pytest.approx(y[1])
    e.reset()
    model = e.flow.solver
    step = model.step

    def fail(value):
        if model.index == 1:
            raise FloatingPointError
        return step(value)

    monkeypatch.setattr(model, "step", fail)
    with pytest.raises(FloatingPointError):
        e.step([0.1])
    assert e.iter == model.index == e.flow.t == 0
    e.close()


def test_closed_loop(device):
    pytest.importorskip("hydrogym")
    from examples.feedback import check

    report = check(device, steps=17, truncate=(4, 17))
    assert report["truncated"]["17"] == pytest.approx(report["adjoint"], abs=1e-12)
    assert abs(report["truncated"]["4"] - report["adjoint"]) > 1e-8
    assert abs(report["adjoint"]) > 1.0e-8


def test_failure_is_atomic(device, monkeypatch):
    s = Solver(mode="coupled", inlet=True, device=device, n=32)
    s.step(0.3)
    before = s.state
    field = s.u.numpy().copy()
    diagnostics = s.diagnostics()
    step = s._step

    def fail(*args):
        step(*args)
        if args[-1] is not None:
            raise RuntimeError("replay failed")

    monkeypatch.setattr(s, "_step", fail)
    with pytest.raises(RuntimeError, match="replay failed"):
        s.rollout([0.1] * 5, gradient=True, checkpoint_interval=2)
    assert s.state == before
    np.testing.assert_array_equal(s.u.numpy(), field)
    assert s.diagnostics() == pytest.approx(diagnostics, abs=1.0e-12)


def test_nonfinite_field(device):
    s = Solver(mode="fluid", device=device, n=32)
    field = np.zeros((2, 32, 32))
    field[0] = np.nan
    with pytest.raises(ValueError):
        s.reset(field=field)
    with pytest.raises(ValueError):
        s.rollout([0.0], feedback=True)


def test_restart_gradient(device, tmp_path):
    """Resume a CPU snapshot and compare every feedback sensitivity."""
    config = dict(
        n=48,
        diameter=8,
        mode="coupled",
        inlet=True,
        initial=(0.21, 0.01),
        stiffness=0.2,
        damping=0.05,
        dt=0.5,
    )
    cpu = Solver(device="cpu", **config)
    cpu.rollout(np.linspace(-0.1, 0.2, 13))
    path = tmp_path / "restart.npz"
    cpu.save(path)
    target = Solver(device=device, **config)
    target.load(path)
    gains = np.linspace(0.5, 4.0, 37)
    q0, j0, g0 = cpu.rollout(gains, gradient=True, feedback=True)
    q, j, g = target.rollout(gains, gradient=True, feedback=True, checkpoint_interval=7)
    assert q.step == q0.step == 50
    assert np.linalg.norm(g0) > 1e-6
    np.testing.assert_allclose(
        [q.y, q.velocity, j], [q0.y, q0.velocity, j0], atol=1e-11, rtol=1e-10
    )
    np.testing.assert_allclose(g, g0, atol=1e-12, rtol=1e-8)
    np.testing.assert_allclose(target.u.numpy(), cpu.u.numpy(), atol=1e-11, rtol=1e-10)


def test_off_interval_restart(device, tmp_path):
    pytest.importorskip("hydrogym")
    from warp_fsi.hydro import make_env

    config = dict(n=32, device=device, mode="coupled", inlet=True)
    other = Solver(**config)
    with make_env(substeps=3, horizon=2, **config) as env:
        env.reset()
        env.step([0.1])
        model = env.flow.solver
        state, field = model.state, model.u.numpy().copy()
        for step in (2, 9):
            other.reset()
            other.rollout(np.zeros(step))
            path = tmp_path / f"step{step}.npz"
            other.save(path)
            with pytest.raises(ValueError, match="outside episode"):
                env.load(path)
            assert env.iter == state.step and env.flow.t == state.time
            assert model.state == state
            np.testing.assert_array_equal(model.u.numpy(), field)
