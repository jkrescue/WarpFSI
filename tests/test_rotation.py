from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from warp_fsi import Case, RigidState, Solver, ibm

CFG = dict(
    n=32,
    mode="coupled",
    axes="xyr",
    inertia=310.0,
    torsion=0.8,
    angular_damping=0.25,
    initial=[[0.1, 0.02], [0.12, -0.01], [0.13, 0.007]],
    interpolation="cubic",
    advection="conservative",
)
A = np.random.default_rng(911).normal(size=(11, 3)) * 0.2


@pytest.mark.parametrize("feedback", [True, False])
def test_rigid_gradient(device, feedback):
    s = Solver(**CFG, device=device, inlet=True)

    def run(a, **kwargs):
        s.reset()
        return s.rollout(a, feedback=feedback, **kwargs)[1:]

    c, g = run(A, gradient=True)
    loss, grad = run(A, gradient=True, checkpoint_interval=4)
    assert loss == pytest.approx(c)
    np.testing.assert_allclose(grad, g, atol=1e-11)
    for i in range(3):
        d = np.zeros_like(A)
        d[:, i] = np.linspace(0.5, 1, len(A))
        fd = (run(A + 1e-5 * d)[0] - run(A - 1e-5 * d)[0]) / 2e-5
        assert abs(fd) > 1e-7
        assert (g * d).sum() == pytest.approx(fd, abs=1e-9, rel=1e-6)


@pytest.mark.parametrize("cubic", [False, True])
def test_disk_exchange(device, cubic):
    # Reconstruct the fluid moment independently on staggered faces.
    with wp.ScopedDevice(device):
        theta = np.arange(19) * 2 * np.pi / 19
        points = 16 + 4 * np.column_stack([np.cos(theta), np.sin(theta)])
        field = wp.zeros((2, 32, 32), dtype=wp.float64)
        q = wp.array([[0.25, 0.01], [-0.3, -0.02], [0.35, 0.03]], dtype=wp.vec2d)
        delta = wp.zeros_like(field)
        impulse = wp.zeros(3, dtype=wp.float64)
        slip = wp.empty(points.shape, dtype=wp.float64)
        kernel = ibm.disk_correction_cubic if cubic else ibm.disk_correction
        wp.launch(
            kernel,
            points.shape,
            inputs=[field, wp.array(points, dtype=wp.float64), q, q, 0.5, 0.4],
            outputs=[delta, impulse, slip],
        )
        u, v = delta.numpy()
        x, y = np.indices(u.shape) + 0.5
        torque = ((x - 16.255) * v - (y - 15.69) * u).sum()
        np.testing.assert_allclose(
            impulse.numpy(), [-u.sum(), -v.sum(), -torque], atol=1e-12
        )
        assert torque == pytest.approx(0.4 * 19 * 16 * 0.03)


def test_restart_torque(device, tmp_path):
    s = Solver(**CFG, device=device)
    prev = s.state
    assert isinstance(prev, RigidState)
    q = s.step(A[0])
    moment = (
        CFG["inertia"] * (q.omega - prev.omega) / s.dt
        + CFG["angular_damping"] * (prev.omega + q.omega) / 2
        + CFG["torsion"] * (q.angle + prev.angle) / 2
    )
    assert moment == pytest.approx(A[0, 2] + s.reaction()["torque"], abs=1e-11)
    path = tmp_path / "checkpoint.npz"
    s.save(path)
    with pytest.raises(ValueError):
        Solver(**(CFG | dict(inertia=311.0)), device=device).load(path)
    s.rollout(A[1:])
    expected = s.u.numpy().copy(), s.q.numpy().copy()
    s.load(path)
    s.rollout(A[1:])
    for actual, reference in zip((s.u, s.q), expected):
        np.testing.assert_allclose(actual.numpy(), reference, atol=1e-11)
    assert np.isfinite(s.wall_slip()["total"])


def test_spin_case(device, tmp_path):
    case = replace(
        Case.preset("spin"),
        steps=len(A),
        sample_every=1,
        actions=A.tolist(),
        gradient=True,
    )
    report = case.run(tmp_path / "spin", device=device)
    assert len(report["axis_derivatives"]) == 3
    history = np.genfromtxt(tmp_path / "spin/history.csv", delimiter=",", names=True)
    assert history["omega"][-1] == pytest.approx(report["state"]["omega"])
    assert history["torque"][-1] == pytest.approx(report["diagnostics"]["torque"])
    for bad in [None, 0, -1, np.nan]:
        with pytest.raises(ValueError):
            Solver(**(CFG | dict(inertia=bad)), device=device)


def test_rigid_control(device):
    pytest.importorskip("hydrogym")
    from warp_fsi.hydro import make_env

    with make_env(**CFG, device=device, substeps=3) as env:
        env.reset()
        obs, r, *_ = env.step(A[0])
        s = Solver(**CFG, device=device)
        _, c, _ = s.rollout(np.repeat(A[:1], 3, axis=0))
        np.testing.assert_allclose(obs, s.q.numpy().ravel(), atol=1e-12)
        assert r == pytest.approx(-c)


def test_rotating_wall_exact_field(device):
    # Linear rigid velocity field with a displaced center, sampled on MAC faces.
    s = Solver(**CFG, device=device)
    i, j = np.indices((32, 32))
    (x, vx), (y, vy), (_, omega) = CFG["initial"]
    field = np.stack((vx - omega * (j + 0.5 - 16 - y), vy + omega * (i + 0.5 - 16 - x)))
    s.u = wp.array(field, dtype=wp.float64, device=device)
    assert s.wall_slip()["total"] < 1e-12


def test_spin_reflection(device):
    # Mirror a centered spinning disk in a uniform stream.
    cfg = Case.preset("spin").solver
    states = []
    for sign in (-1, 1):
        s = Solver(
            **(cfg | dict(initial=[[0.0, 0.0], [0.0, 0.0], [0.0, sign * 0.005]])),
            device=device,
        )
        q, _, _ = s.rollout(np.zeros((60, 3)))
        assert 0 < sign * q.omega < 0.005
        states.append(
            [
                q.x,
                sign * q.y,
                sign * q.angle,
                sign * q.omega,
                sign * s.reaction()["torque"],
            ]
        )
    np.testing.assert_allclose(*states, atol=1e-11)
