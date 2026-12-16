import numpy as np
import pytest
import warp as wp

from warp_fsi import Solver, flow


@pytest.mark.parametrize("inlet", [False, True])
@pytest.mark.parametrize("n", [31, 32])
def test_transpose(device, inlet, n):
    a, b = np.random.default_rng(120).normal(size=(2, 2, n, n))
    with wp.ScopedDevice(device):
        op = flow.Projector(n, inlet=inlet)
        u = wp.array(a, dtype=wp.float64, requires_grad=True)
        out = wp.empty_like(u)
        rhs = wp.empty((n, n), dtype=wp.float64, requires_grad=True)
        phi = wp.empty_like(rhs)
        with wp.Tape() as tape:
            op(u, out, rhs=rhs, phi=phi, tape=tape)
        tape.backward(grads={out: wp.array(b, dtype=wp.float64)})
        assert np.vdot(out.numpy(), b) == pytest.approx(
            np.vdot(a, u.grad.numpy()), abs=1e-10
        )
        np.testing.assert_array_equal(a, u.numpy())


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


def test_momentum_flux(device):
    from examples.loads import check

    result = check(device, n=64, diameter=8, steps=180)
    assert max(result["relative_errors"]) < 0.01
    assert result["relative_errors"][1] < 0.005


def test_validation_records():
    import json
    from pathlib import Path
    from statistics import median

    root = Path(__file__).resolve().parents[1] / "results/v04"
    wake = [
        json.loads(line) for line in (root / "wake32.jsonl").read_text().splitlines()
    ]
    assert [r["t"] for r in wake] == list(range(1, 56))
    assert abs(wake[-1]["cd"] / 1.57 - 1) < 0.05
    assert wake[-1]["slip"] < 0.01
    assert max(r["div"] for r in wake) < 1e-10
    base = json.loads((root / "baseline.json").read_text())
    for name in ("profile", "long"):
        data = json.loads((root / f"{name}.json").read_text())
        for mode in ("forward", "full", "segmented"):
            item = data[mode]
            assert len(item["seconds"]) == 5 and min(item["seconds"]) > 0
            assert median(item["seconds"]) == item["median_s"]
            for key in ("state", "cost"):
                np.testing.assert_allclose(
                    item[key], data["forward"][key], atol=1e-11, rtol=1e-9
                )
        full, segmented = data["full"], data["segmented"]
        error = np.abs(np.subtract(full["gradient"], segmented["gradient"]))
        assert error.shape == (full["steps"],)
        assert error.max() == data["gradient_max_error"] < 1e-10
        assert segmented["warp_pool_peak_bytes"] < full["warp_pool_peak_bytes"]
        if name == "profile":
            np.testing.assert_allclose(
                full["gradient"], base["full"]["gradient"], atol=1e-11, rtol=1e-9
            )


@pytest.mark.parametrize("n", [31, 32])
def test_mixed_pressure_modes(device, n):
    # Neumann inlet and Dirichlet outlet, periodic transverse direction.
    s = Solver(mode="fluid", n=n, inlet=True, device=device)
    i, j = np.indices((n, n))
    with s._scope():
        for xmode, ymode in ((0, 0), (2, 3), (n - 1, n // 2)):
            kx = (xmode + 0.5) * np.pi / n
            ky = 2 * np.pi * ymode / n
            exact = np.cos(kx * (i + 0.5)) * np.cos(ky * j)
            eigenvalue = -4 * (np.sin(kx / 2) ** 2 + np.sin(ky / 2) ** 2)
            p = s.project.solve(s.xp.asarray(eigenvalue * exact))
            if s.device.is_cuda:
                p = s.xp.asnumpy(p)
            np.testing.assert_allclose(p, exact, rtol=0, atol=2e-12)


def test_damped_step_convergence(device):
    # Exact underdamped response to constant forcing from rest.
    mass, c, k, force, t = 2.0, 0.8, 3.0, 0.7, 3.0
    decay = c / (2 * mass)
    w = np.sqrt(k / mass - decay**2)
    e = np.exp(-decay * t)
    y = force / k * (1 - e * (np.cos(w * t) + decay / w * np.sin(w * t)))
    v = force / mass * e * np.sin(w * t) / w
    errors = []
    for steps in (24, 48, 96):
        s = Solver(
            mode="oscillator",
            device=device,
            mass=mass,
            damping=c,
            stiffness=k,
            dt=t / steps,
        )
        q, _, _ = s.rollout(np.full(steps, force))
        errors.append(np.hypot(q.y - y, q.velocity - v))
    ratios = np.divide(errors[:-1], errors[1:])
    np.testing.assert_allclose(ratios, 4, rtol=0.02)
    assert errors[-1] < 1e-4


def test_feedback_windows():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results/v04"
    cpu, gpu = json.loads((root / "windows.json").read_text())
    assert cpu["device"] == "cpu" and gpu["device"].startswith("cuda:")
    for case in (cpu, gpu):
        assert case["steps"] == 1024
        assert (
            case["neighboring_costs"]["3.1"]
            < case["cost"]
            < case["neighboring_costs"]["2.9"]
        )
        assert case["cost"] == pytest.approx(case["replay_cost"], abs=1e-10)
        assert case["adjoint"] == pytest.approx(case["finite_difference"], rel=1e-6)
        assert set(case["truncated"]) == {"8", "32", "128", "512"}
    assert cpu["truncated"] == pytest.approx(gpu["truncated"], rel=1e-8, abs=1e-11)
    assert cpu["adjoint"] == pytest.approx(gpu["adjoint"], rel=1e-8)


def test_domain_sweep():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "results"
    with np.load(root / "validation/traces.npz") as traces:
        ref = traces["wide"][-1]
    for width in (32, 40):
        path = root / f"v04/domain{width}.jsonl"
        series = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r["t"] for r in series] == list(range(1, 56))
        end = series[-1]
        assert end["t"] == ref["t"]
        assert max(r["div"] for r in series) < 1e-10
        assert abs(end["cd"] / 1.57 - 1) < 0.05
        assert abs(end["recirculation"] / ref["recirculation"] - 1) < 0.01
