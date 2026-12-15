"""HydroGym adapter; one action is held across consecutive physical steps."""

import numpy as np
from hydrogym.core import FlowEnv

from .solver import Solver


class _Motion:
    num_inputs = 1
    num_outputs = 2
    MAX_CONTROL = 1.0

    def __init__(self, solver):
        self.solver = solver
        self.reset()

    def reset(self, q0=None, t=0.0):
        if t or (q0 is not None and not np.array_equal(q0, self.solver.initial)):
            raise ValueError("Only a full reset to the initial flow is supported")
        self.solver.reset()
        self.t = 0.0

    def copy_state(self):
        return self.get_observations()

    def get_observations(self):
        q = self.solver.state
        return np.array([q.y, q.velocity])

    def evaluate_objective(self):
        return self.solver.state.y**2


class _Stepper:
    def __init__(self, flow):
        self.flow = flow
        self.dt = flow.solver.dt

    def reset(self):
        pass

    def step(self, iteration, control):
        force = np.asarray(control, dtype=float)
        if force.shape != (1,) or abs(force[0]) > self.flow.MAX_CONTROL:
            raise ValueError("Expected one force in [-1,1]")
        self.flow.t = self.flow.solver.step(force[0]).time


def make_env(*, substeps=1, mode="coupled", **config):
    if mode not in ("coupled", "oscillator"):
        raise ValueError("HydroGym requires a dynamic body")
    if type(substeps) is not int or substeps < 1:
        raise ValueError("Expected a positive integer substep count")
    return FlowEnv(
        dict(
            flow=_Motion,
            flow_config=dict(solver=Solver(mode=mode, **config)),
            solver=_Stepper,
            actuation_config=dict(num_substeps=substeps, reward_aggregation="sum"),
        )
    )


def register():
    """Register only on explicit request; leave other Gym environments untouched."""
    import gymnasium as gym

    name = "hydrogym-warp/PeriodicCylinder-v0"
    if name not in gym.registry:
        gym.register(id=name, entry_point="warp_fsi.hydro:make_env")
    elif gym.spec(name).entry_point != "warp_fsi.hydro:make_env":
        raise ValueError(f"Conflicting environment: {name}")
    return name
