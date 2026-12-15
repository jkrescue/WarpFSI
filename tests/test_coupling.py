import numpy as np
import pytest

from warp_fsi import Solver


@pytest.mark.parametrize("steps", [1, 8, 32])
def test_coupled_gradient(device, steps):
    solver = Solver(device=device, mode="coupled", n=32, initial=(0.23, 0.01))
    a = np.sin(np.arange(steps)) * 0.3
    d = np.cos(np.arange(steps))
    _, _, g = solver.rollout(a, gradient=True)

    def evaluate(x):
        solver.reset()
        return solver.rollout(x)[1]

    eps = 1.0e-5
    fd = (evaluate(a + eps * d) - evaluate(a - eps * d)) / (2 * eps)
    assert abs(fd) > 1.0e-6
    assert g @ d == pytest.approx(fd, rel=1.0e-6)


def test_exchange(device):
    solver = Solver(device=device, mode="coupled", n=32, stiffness=0, iters=24)
    state, _, _ = solver.rollout([0.5] * 30)
    data = solver.diagnostics()
    assert state.step == 30
    assert 0 < data["fluid_momentum_y"] < 0.5 * state.time
    assert data["fluid_momentum_y"] + solver.mass * state.velocity == pytest.approx(
        0.5 * state.time, abs=1.0e-10
    )
    assert data["slip"] < 0.01
    assert data["max_div"] < 1.0e-10


def test_uniform_and_periodic_motion(device):
    flow = Solver(device=device, mode="fluid", n=32)
    flow.step()
    assert flow.diagnostics()["mean_u"] == pytest.approx(0.1)
    for y in (0.13, 32.13, -31.87):
        s = Solver(mode="prescribed", n=32, device=device, initial=(y, 0))
        assert s.step(0.01).y == pytest.approx(y + 0.005)
        if y == 0.13:
            baseline = s.diagnostics()
        else:
            assert s.diagnostics() == pytest.approx(baseline, abs=1e-10)
