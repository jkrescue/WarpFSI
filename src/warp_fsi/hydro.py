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
        self.num_inputs = solver.ndof
        self.num_outputs = 2 * solver.ndof
        self.reset()

    def reset(self, q0=None, t=0.0):
        if t or (
            q0 is not None and not np.array_equal(q0, self.solver.initial.ravel())
        ):
            raise ValueError("Only a full reset to the initial flow is supported")
        self.solver.reset()
        self.t = 0.0

    def copy_state(self):
        return self.get_observations()

    def get_observations(self):
        q = self.solver.state
        if self.solver.ndof == 3:
            return np.array([q.x, q.velocity_x, q.y, q.velocity, q.angle, q.omega])
        if self.solver.ndof == 2:
            return np.array([q.x, q.velocity_x, q.y, q.velocity])
        return np.array([q.y, q.velocity])

    def evaluate_objective(self):
        q = self.solver.state
        return (
            q.y**2
            + (q.x**2 if self.solver.ndof > 1 else 0.0)
            + (q.angle**2 if self.solver.ndof == 3 else 0.0)
        )


class _Stepper:
    def __init__(self, flow):
        self.flow = flow
        self.dt = flow.solver.dt

    def reset(self):
        pass

    def step(self, iteration, control):
        force = np.asarray(control, dtype=float)
        if (
            force.shape != (self.flow.num_inputs,)
            or not np.isfinite(force).all()
            or np.any(np.abs(force) > self.flow.MAX_CONTROL)
        ):
            raise ValueError("Expected one force per axis in [-1,1]")
        self.flow.t = self.flow.solver.step(
            force[0] if self.flow.num_inputs == 1 else force
        ).time


class _Environment(FlowEnv):
    """Commit all substeps of a control interval together."""

    def step(self, action):
        model = self.flow.solver
        frame = model._capture()
        old_iter = self.iter
        try:
            return super().step(action)
        except Exception:
            model._restore(frame)
            self.flow.t = model.index * model.dt
            self.iter = old_iter
            raise

    def check_complete(self):
        return self.iter >= self.max_steps

    def save(self, path):
        self.flow.solver.save(path)

    def load(self, path):
        model = self.flow.solver
        frame = model._capture()
        state = model.load(path)
        if state.step % self.num_substeps or state.step > self.max_steps:
            model._restore(frame)
            raise ValueError("Checkpoint outside episode or off control boundary")
        self.iter = state.step
        self.flow.t = state.time
        return self.flow.get_observations()


def make_env(*, substeps=1, mode="coupled", horizon=1000000, **config):
    if mode not in ("coupled", "oscillator"):
        raise ValueError("HydroGym requires a dynamic body")
    if type(substeps) is not int or substeps < 1:
        raise ValueError("Expected a positive integer substep count")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Expected positive control horizon")
    return _Environment(
        dict(
            max_steps=horizon * substeps,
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
