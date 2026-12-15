import numpy as np
import pytest

from warp_fsi.structure import Oscillator


@pytest.mark.parametrize("substeps", [1, 4])
def test_replay(device, substeps):
    pytest.importorskip("hydrogym")
    from warp_fsi.hydro import oscillator_env

    model = Oscillator(damping=0.1)
    env = oscillator_env(model, device=device, substeps=substeps)
    initial, _ = env.reset(seed=7)
    actions = [0.2, -0.1, 0.5]
    total = 0.0
    for action in actions:
        obs, reward, terminated, truncated, _ = env.step(np.array([action]))
        assert not terminated and not truncated
        total += reward
    final, cost, _ = model.rollout(initial, np.repeat(actions, substeps), device=device)
    np.testing.assert_allclose(final, obs, atol=1.0e-12)
    assert total == pytest.approx(-cost, abs=1.0e-12)
    np.testing.assert_array_equal(env.reset()[0], initial)
    env.close()
