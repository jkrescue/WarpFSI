"""Short-horizon force optimization and independent HydroGym replay."""

import argparse
import json

import numpy as np
import warp as wp

from warp_fsi import Solver
from warp_fsi.hydro import make_env


def optimize(device, iterations=5):
    config = dict(
        device=device,
        n=48,
        diameter=8,
        inlet=True,
        mode="coupled",
        initial=(0.25, 0.01),
        dt=0.5,
        stiffness=0.2,
        damping=0.05,
    )
    s = Solver(**config)
    hold = 4
    penalty = 0.02
    limit = 0.2
    actions = np.zeros(12)

    def evaluate(x, gradient=False):
        s.reset()
        _, cost, grad = s.rollout(np.repeat(x, hold), gradient=gradient)
        weight = hold * s.dt * penalty
        if gradient:
            grad = grad.reshape(-1, hold).sum(axis=1) + 2 * weight * x
        return cost + weight * (x @ x), cost, grad

    scores = []
    for _ in range(iterations):
        loss, _, grad = evaluate(actions, True)
        scores.append(float(loss))
        for scale in (1.0, 0.25, 0.0625, 0.015625):
            proposal = np.clip(actions - scale * grad, -limit, limit)
            if evaluate(proposal)[0] < loss:
                actions = proposal
                break
        else:
            break
    loss, cost, _ = evaluate(actions)
    scores.append(float(loss))
    with make_env(substeps=hold, **config) as env:
        env.reset(seed=7)
        replay = 0.0
        for a in actions:
            _, r, terminated, truncated, _ = env.step(np.array([a]))
            if terminated or truncated:
                raise RuntimeError("Unexpected end of replay")
            replay -= r
    if not np.isclose(replay, cost, atol=1e-10, rtol=1e-9) or not loss < scores[0]:
        raise ArithmeticError("Cost or replay check failed")
    return dict(
        objectives=scores,
        forces=actions.tolist(),
        displacement_cost=cost,
        replay_cost=replay,
        peak_force=float(max(abs(actions))),
    )


if __name__ == "__main__":
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    print(json.dumps(optimize(p.parse_args().device), indent=2))
