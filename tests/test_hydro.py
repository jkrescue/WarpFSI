import numpy as np
import pytest

from warp_fsi import Solver


@pytest.mark.parametrize(
    "mode,scheme",
    [("coupled", "linear"), ("coupled", "cubic"), ("oscillator", "linear")],
)
@pytest.mark.parametrize("substeps", [1, 4])
def test_replay(device, substeps, mode, scheme):
    pytest.importorskip("hydrogym")
    from warp_fsi.hydro import make_env

    config = dict(
        device=device,
        mode=mode,
        interpolation=scheme,
        n=32,
        initial=(0.23, 0.01),
        damping=0.1,
    )
    env = make_env(substeps=substeps, **config)
    actions = [0.2, -0.1, 0.5]
    model = Solver(**config)
    final, cost, _ = model.rollout(np.repeat(actions, substeps))
    for _ in range(2):
        obs, _ = env.reset(seed=7)
        np.testing.assert_array_equal(obs, config["initial"])
        total = 0.0
        for action in actions:
            obs, reward, terminated, truncated, _ = env.step(np.array([action]))
            assert not terminated and not truncated
            total += reward
        np.testing.assert_allclose([final.y, final.velocity], obs, atol=1.0e-12)
        assert total == pytest.approx(-cost, abs=1.0e-12)
    env.close()


def test_registered_env(device):
    pytest.importorskip("hydrogym")
    import gymnasium as gym

    from warp_fsi.hydro import register

    name = register()
    assert name == register()
    with gym.make(name, device=device, n=32) as env:
        env.reset(seed=1)
        obs, reward, *_ = env.step(np.array([0.2]))
        assert 0 < obs[0] < 0.1
        assert reward < 0
