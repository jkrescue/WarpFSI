"""Closed-loop shared-gain gradient against independent HydroGym evaluations."""

import argparse
import json

import numpy as np
import warp as wp

from warp_fsi import Solver
from warp_fsi.hydro import make_env


def check(device, steps=64, truncate=(), advection="advective"):
    if steps < 1 or any(k < 1 or k > steps for k in truncate):
        raise ValueError("Require positive windows no longer than the trajectory")
    cfg = dict(
        device=device,
        advection=advection,
        n=48,
        diameter=8,
        mode="coupled",
        inlet=True,
        dt=0.5,
        stiffness=0.2,
        damping=0.05,
        initial=(0.25, 0.01),
    )
    s = Solver(**cfg)
    gain = 3.0
    q, cost, g = s.rollout(
        np.full(steps, gain), gradient=True, checkpoint_interval=8, feedback=True
    )
    with make_env(**cfg) as env:

        def run(k):
            obs, _ = env.reset()
            loss = 0.0
            for _ in range(steps):
                force = -np.tanh(k * obs[1])
                obs, reward, done, truncated, _ = env.step([force])
                if done or truncated:
                    raise RuntimeError("Incomplete trajectory")
                loss -= reward
            return obs, loss

        final, replay = run(gain)
        eps = 1.0e-4
        fd = (run(gain + eps)[1] - run(gain - eps)[1]) / (2 * eps)
        costs = (
            {str(k): run(k)[1] for k in (gain - 0.1, gain + 0.1)} if truncate else {}
        )
    np.testing.assert_allclose(
        [q.y, q.velocity, cost], [*final, replay], atol=1e-11, rtol=1e-10
    )
    np.testing.assert_allclose(g.sum(), fd, rtol=1e-5, atol=1e-10)
    # Reuse the same trajectory but discard adjoints across window boundaries.
    partial = {}
    for window in truncate:
        s.reset()
        value = derivative = 0.0
        for i in range(0, steps, window):
            _, block, grad = s.rollout(
                np.full(min(window, steps - i), gain),
                gradient=True,
                checkpoint_interval=8,
                feedback=True,
            )
            value += block
            derivative += float(grad.sum())
        np.testing.assert_allclose(value, cost, rtol=1e-10, atol=1e-11)
        partial[str(window)] = derivative
    return dict(
        device=str(s.device),
        advection=advection,
        truncated=partial,
        neighboring_costs=costs,
        steps=steps,
        gain=gain,
        cost=cost,
        replay_cost=replay,
        adjoint=float(g.sum()),
        finite_difference=fd,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--advection", choices=["advective", "conservative"], default="advective"
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--truncate", nargs="+", type=int, default=())
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    print(json.dumps(check(**vars(p.parse_args())), indent=2))
