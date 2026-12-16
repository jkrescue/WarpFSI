from dataclasses import replace

import numpy as np
import pytest

from examples.compose import trajectory
from warp_fsi import Case, Solver

INITIAL = ((0.07, -0.01), (0.13, 0.01))
A = np.random.default_rng(43).normal(size=(9, 2)) * 0.1


def model(device, **kw):
    return Solver(n=32, mode="coupled", axes="xy", device=device, initial=INITIAL, **kw)


def test_native(device):
    s = model(device, inlet=True, iters=1)
    q, u, c, g = trajectory(A[:3], device=device, axes="xy")
    _, cost, grad = s.rollout(A[:3], gradient=True)
    for actual, expected in ((s.q.numpy(), q), (s.u.numpy(), u), (cost, c), (grad, g)):
        np.testing.assert_allclose(actual, expected, atol=1e-11)


@pytest.mark.parametrize("feedback", [False, True])
def test_gradient(device, feedback):
    s = model(device, inlet=True, interpolation="cubic", advection="conservative")

    def run(a, **kwargs):
        s.reset()
        return s.rollout(a, feedback=feedback, **kwargs)[1:]

    c, g = run(A, gradient=True)
    cost, grad = run(A, gradient=True, checkpoint_interval=4)
    np.testing.assert_allclose(grad, g, atol=1e-11)
    assert cost == pytest.approx(c)
    for k in range(2):
        d = np.zeros_like(A)
        d[:, k] = np.linspace(1, 2, len(A))
        fd = (run(A + 1e-5 * d)[0] - run(A - 1e-5 * d)[0]) / 2e-5
        assert abs(fd) > 1e-7
        assert (g * d).sum() == pytest.approx(fd, rel=1e-6, abs=1e-9)


def test_momentum(device):
    s = model(device, stiffness=0, advection="conservative", interpolation="cubic")

    def momentum():
        return s.u.numpy().sum(axis=(1, 2)) + s.mass * s.q.numpy()[:, 1]

    start = momentum()
    s.rollout(A)
    np.testing.assert_allclose(momentum() - start, s.dt * A.sum(axis=0), atol=1e-10)


def test_restart(device, tmp_path):
    s = model(device, inlet=True)
    s.rollout(A[:4])
    path = tmp_path / "state.npz"
    s.save(path)
    t = model(device, inlet=True)
    t.load(path)
    for obj in (s, t):
        obj.rollout(A[4:])
    for field in ("u", "q"):
        np.testing.assert_allclose(
            getattr(t, field).numpy(), getattr(s, field).numpy(), atol=1e-12
        )
    with pytest.raises(ValueError):
        Solver(n=32, mode="coupled", inlet=True, device=device).load(path)
    start = s.state
    u = s.u.numpy().copy()
    with pytest.raises(ValueError):
        s.rollout([0.1, 0.2])
    with pytest.raises(FloatingPointError):
        s.step([1e6, 0])
    assert s.state == start
    np.testing.assert_array_equal(s.u.numpy(), u)


def test_hydro(device):
    pytest.importorskip("hydrogym")
    from warp_fsi.hydro import make_env

    env = make_env(mode="coupled", axes="xy", device=device, n=32, initial=INITIAL)
    assert env.action_space.shape == (2,) and env.observation_space.shape == (4,)
    np.testing.assert_allclose(env.reset()[0], np.ravel(INITIAL))
    obs, reward, *_ = env.step(A[0])
    s = model(device)
    _, c, _ = s.rollout(A[:1])
    np.testing.assert_allclose(obs, s.q.numpy().ravel())
    assert reward == pytest.approx(-c)


def test_case(device, tmp_path):
    case = replace(
        Case.preset("planar"),
        steps=len(A),
        actions=A.tolist(),
        gradient=True,
        sample_every=3,
        checkpoint_interval=4,
    )
    folder = tmp_path / "case"
    case.run(folder, device=device)
    assert np.load(folder / "gradient.npy").shape == A.shape
    assert len(np.genfromtxt(folder / "history.csv", names=True, delimiter=",")) == 3


@pytest.mark.parametrize("x", [-11.0, 10.0])
def test_stencil(device, x):
    with pytest.raises(ValueError, match="stencil"):
        Solver(
            n=32,
            mode="coupled",
            axes="xy",
            device=device,
            interpolation="cubic",
            initial=[[x, 0], [0, 0]],
        )


def test_planar_reference(request, device, tmp_path):
    if not request.config.getoption("--long-cases"):
        pytest.skip("Use --long-cases for 21600 steps")
    from examples.validate import planar_summary

    folder = tmp_path / "ur6"
    Case.preset("planar").run(folder, device=device)
    row = planar_summary(folder, 6)
    for key, value in dict(
        mean_x_D=0.5506052,
        rms_x_D=0.0176686,
        rms_y_D=0.3927472,
        fx_D_U=0.3059243,
        fy_D_U=0.1529628,
    ).items():
        assert row[key] == pytest.approx(value, rel=1e-4)
    assert row["final_slip"] < 0.01
    assert row["final_max_div"] < 1e-12
