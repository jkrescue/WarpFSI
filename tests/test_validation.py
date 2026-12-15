import numpy as np
import pytest

from warp_fsi import Solver
from warp_fsi._projection import OutletProjection, Projection


@pytest.mark.parametrize("scheme", [Projection, OutletProjection])
@pytest.mark.parametrize("n", [31, 32])
def test_transpose(scheme, n):
    a, b = np.random.default_rng(120).normal(size=(2, 2, n, n))
    op = scheme(n, np)
    assert np.vdot(op.apply(a), b) == pytest.approx(
        np.vdot(a, op.transpose(b)), abs=1.0e-10
    )


def test_open_gradient(device):
    s = Solver(
        device=device,
        n=32,
        diameter=6,
        inlet=True,
        mode="coupled",
        initial=(0.13, 0.02),
    )
    a = np.linspace(-0.05, 0.07, 12)
    d = np.cos(np.arange(len(a)))

    def cost(alpha):
        s.reset()
        return s.rollout(a + alpha * d)[1]

    _, _, g = s.rollout(a, gradient=True)
    fd = (cost(1.0e-5) - cost(-1.0e-5)) / 2.0e-5
    assert abs(fd) > 1.0e-6
    assert g @ d == pytest.approx(fd, rel=1.0e-6)


def test_inlet(device):
    s = Solver(device=device, n=64, diameter=8, inlet=True)
    s.rollout([0.0] * 40)
    r = s.diagnostics()
    assert r["reaction_x"] > 0
    assert abs(r["reaction_y"]) < 1e-10
    assert r["max_div"] < 1e-11
    np.testing.assert_allclose(s.u.numpy()[0, 0], 0.1, atol=1.0e-13)
    assert float(s.project.outlet.mean()) == pytest.approx(0.1, abs=1.0e-11)


def test_vortex(device):
    from examples.vortex import decay

    e1, e2 = decay(32, device), decay(64, device)
    assert e2 < 4e-5 and e1 / e2 > 3.9


def test_mirror_symmetry(device):
    states = []
    for sign in (1, -1):
        s = Solver(
            device=device,
            n=48,
            diameter=8,
            inlet=True,
            mode="coupled",
            initial=(sign * 0.27, 0.0),
        )
        q, cost, _ = s.rollout(sign * 0.1 * np.sin(np.arange(20)))
        states.append(
            [sign * q.y, sign * q.velocity, cost, sign * s.diagnostics()["reaction_y"]]
        )
    np.testing.assert_allclose(*states, atol=1e-12)


def test_outlet_uniform_and_reset(device):
    s = Solver(mode="fluid", inlet=True, device=device, n=31)
    field = np.zeros((2, 31, 31))
    field[0] = 0.1
    s.reset(field=field)
    s.rollout(np.zeros(12))
    np.testing.assert_allclose(s.u.numpy(), field, atol=1e-14)
    with pytest.raises(ValueError):
        s.reset(field=field * 2)


def test_forced_motion(device):
    from examples.motion import trace

    data = list(trace("forced", device, n=48, d=6, ur=2.0, cycles=1))
    for row in data:
        assert row["y"] == pytest.approx(0.1 * np.sin(np.pi * row["t"]), abs=1e-12)
        assert row["div"] < 1.0e-10


def test_reaction_balance(device):
    s = Solver(
        mode="coupled",
        device=device,
        n=48,
        diameter=8,
        initial=(0.21, 0.02),
        damping=0.2,
        stiffness=0.3,
        dt=0.25,
        inlet=True,
    )
    before = s.state
    after = s.step(0.1)
    r = s.diagnostics()
    acc = (after.velocity - before.velocity) / s.dt
    lhs = (
        s.mass * acc
        + s.c * (before.velocity + after.velocity) / 2
        + s.k * (before.y + after.y) / 2
    )
    assert lhs == pytest.approx(0.1 + r["reaction_y"], abs=1.0e-11)
    assert np.isfinite(r["state_slip"])


def test_control_replay(device):
    pytest.importorskip("hydrogym")
    from examples.control import optimize

    trial = optimize(device, iterations=1)
    assert trial["peak_force"] <= 0.2
    assert trial["objectives"][-1] < trial["objectives"][0]
    assert trial["replay_cost"] == pytest.approx(trial["displacement_cost"], abs=1e-10)


def test_frequency():
    from examples.review import frequency

    t = np.arange(0, 80, 0.2)
    assert frequency(t, np.sin(2 * np.pi * 0.166 * t)) == pytest.approx(
        0.166, rel=0.0001
    )
    with pytest.raises(ValueError):
        frequency(t, t)


def test_control_gradient_across_cells(device):
    # Net translation crosses multiple interpolation stencils.
    s = Solver(
        mode="coupled",
        n=32,
        diameter=6,
        initial=(0.17, 0.08),
        mass=200.0,
        stiffness=0.0,
        dt=0.5,
        inlet=True,
        device=device,
    )
    a = np.zeros(32)
    direction = np.random.default_rng(3).normal(size=len(a))
    state, _, g = s.rollout(a, gradient=True)
    assert state.y > 1.0

    def value(eps):
        s.reset()
        return s.rollout(eps * direction)[1]

    eps = 1.0e-5
    reference = (value(eps) - value(-eps)) / (2 * eps)
    assert g @ direction == pytest.approx(reference, rel=1e-5)


def test_archived_statistics():
    import json
    from pathlib import Path

    from examples.review import summary

    root = Path(__file__).resolve().parents[1] / "results/validation"
    expected = json.loads((root / "summary.json").read_text())
    with np.load(root / "traces.npz") as traces:
        stats = summary(traces)
    assert stats.keys() == expected.keys()
    for key, value in stats.items():
        assert value == pytest.approx(expected[key], rel=1e-8, abs=1e-11)
    assert abs(stats["fine"]["cd_error_pct"]) < 5
    assert abs(stats["fine"]["cd"] / stats["wide"]["cd"] - 1) < 0.02
    assert abs(stats["re100high"]["st_error_pct"]) < 5
    assert stats["forced"]["motion_error"] < 1.0e-10
