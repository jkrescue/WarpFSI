"""HydroGym integration fixture: structural dynamics only, no fluid load."""

import numpy as np
from hydrogym.core import FlowEnv

from .structure import Oscillator


class _Motion:
    num_inputs = 1
    num_outputs = 2
    MAX_CONTROL = 1.0

    def __init__(self, initial):
        self.reset(initial)

    def reset(self, q0, t=0.0):
        self.q = np.array(q0, dtype=float, copy=True)
        self.t = t

    def copy_state(self):
        return self.q.copy()

    def get_observations(self):
        return self.copy_state()

    def evaluate_objective(self):
        return float(self.q[0] ** 2)


class _Stepper:
    def __init__(self, flow, model, device):
        self.flow, self.model, self.device = flow, model, device
        self.dt = model.dt

    def reset(self):
        pass

    def step(self, iteration, control):
        force = np.asarray(control, dtype=float)
        if force.shape != (1,) or abs(force[0]) > self.flow.MAX_CONTROL:
            raise ValueError("Expected one force in [-1,1]")
        self.flow.q, _, _ = self.model.rollout(self.flow.q, force, device=self.device)
        self.flow.t += self.dt


def oscillator_env(model: Oscillator, *, initial=(1.0, 0.0), device="auto", substeps=1):
    return FlowEnv(
        dict(
            flow=_Motion,
            flow_config=dict(initial=initial),
            solver=_Stepper,
            solver_config=dict(model=model, device=device),
            actuation_config=dict(num_substeps=substeps, reward_aggregation="sum"),
        )
    )
