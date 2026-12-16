"""Portable case definitions and the shared Python/CLI execution path."""

import csv
import json
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import warp as wp

from .solver import Solver


def _json(data):
    return json.dumps(data, indent=2, allow_nan=False) + "\n"


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate case key {name!r}")
        result[name] = value
    return result


@dataclass(frozen=True)
class Case:
    """One time window. Solver settings use lattice units. Device is chosen at run time."""

    solver: dict
    steps: int
    actions: float | list[float] | list[list[float]] = 0.0
    sample_every: int = 1
    feedback: bool = False
    gradient: bool = False
    checkpoint_interval: int | None = None

    def __post_init__(self):
        if type(self.solver) is not dict or "device" in self.solver:
            raise ValueError("Use a solver object and select device at run time")
        for name in ("steps", "sample_every"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.feedback) is not bool or type(self.gradient) is not bool:
            raise ValueError("feedback and gradient must be booleans")
        if self.checkpoint_interval is not None and (
            not self.gradient
            or type(self.checkpoint_interval) is not int
            or self.checkpoint_interval < 1
        ):
            raise ValueError(
                "checkpoint_interval requires gradient=true and a positive interval"
            )
        values = self.actions
        axes = self.solver.get("axes", "y")
        planar = axes in ("xy", "xyr")
        if isinstance(values, list):
            if len(values) != self.steps:
                raise ValueError("Provide one action per step or one constant")
            if planar:
                if any(
                    type(pair) is not list or len(pair) != len(axes) for pair in values
                ):
                    raise ValueError("Expected one action per axis per step")
                values = [a for pair in values for a in pair]
        else:
            if planar and values != 0:
                raise ValueError("Use action vectors or scalar zero for multiple axes")
            values = [values]
        if any(type(x) not in (int, float) or not np.isfinite(x) for x in values):
            raise ValueError("Actions must be finite numbers")

    @classmethod
    def preset(cls, name):
        """Create an editable example using the same inputs as the validation cases."""
        if name == "cylinder":
            return cls(
                dict(mode="fixed", n=192, diameter=12, reynolds=40, inlet=True, dt=1.0),
                steps=4800,
                sample_every=120,
            )
        if name == "feedback":
            return cls(
                dict(
                    mode="coupled",
                    n=48,
                    diameter=8,
                    reynolds=40,
                    inlet=True,
                    dt=0.5,
                    initial=[0.25, 0.01],
                    stiffness=0.2,
                    damping=0.05,
                ),
                steps=64,
                actions=3.0,
                feedback=True,
                gradient=True,
                checkpoint_interval=8,
                sample_every=8,
            )
        if name == "spin":
            return cls(
                dict(
                    mode="coupled",
                    axes="xyr",
                    n=64,
                    diameter=12,
                    dt=0.5,
                    interpolation="cubic",
                    marker_spacing=0.75,
                    advection="conservative",
                    inertia=float(18 * np.pi * 36),
                    initial=[[0.0, 0.0], [0.0, 0.0], [0.0, 0.005]],
                ),
                steps=600,
                sample_every=5,
            )
        if name == "planar":
            cfg = cls.preset("free").solver
            cfg.update(
                axes="xy",
                initial=[[0.0, 0.0], cfg["initial"]],
                marker_spacing=0.75,
                interpolation="cubic",
                advection="conservative",
            )
            return cls(cfg, steps=21600, sample_every=18)
        if name == "free":
            mass = float(np.pi * 6**2)
            omega = 2 * np.pi * 0.1 / (12 * 6)
            return cls(
                dict(
                    mode="coupled",
                    n=192,
                    diameter=12,
                    reynolds=100,
                    inlet=True,
                    dt=0.8,
                    initial=[0.6, 0.0],
                    mass=mass,
                    stiffness=float(2 * mass * omega**2),
                ),
                steps=12600,
                sample_every=18,
            )
        raise ValueError(f"Unknown preset {name!r}")

    @classmethod
    def load(cls, path):
        data = json.loads(
            Path(path).read_text(encoding="utf8"), object_pairs_hook=_unique
        )
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return cls(**data)

    def save(self, path):
        data = _json(asdict(self))
        with Path(path).open("x", encoding="utf8") as stream:
            stream.write(data)

    def run(self, output, *, device="cuda:0", restart=None):
        """Write a new run directory only on success. Costs and gradients span this window."""
        target = Path(output)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Output already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".warp-fsi-") as tmp:
            folder = Path(tmp)
            self.save(folder / "case.json")
            model = Solver(device=device, **self.solver)
            if restart is not None:
                model.load(restart)
            if model.mode == "fixed" and model.iters == 0:
                raise ValueError(
                    "A fixed cylinder requires at least one boundary correction"
                )
            start = model.index
            actions = (
                self.actions
                if isinstance(self.actions, list)
                else np.full(
                    (self.steps, model.ndof) if model.ndof > 1 else self.steps,
                    self.actions,
                )
            )
            with (folder / "history.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                forces = model.mode in ("fixed", "coupled", "prescribed")
                writer.writerow(
                    ["step", "time"]
                    + (["x", "velocity_x"] if model.ndof > 1 else [])
                    + ["y", "velocity"]
                    + (["angle", "omega"] if model.ndof == 3 else [])
                    + (["reaction_x", "reaction_y"] if forces else [])
                    + (["torque"] if model.ndof == 3 else [])
                )

                def observe(index):
                    offset = index - start
                    if offset % self.sample_every and offset != self.steps:
                        return
                    q = model.state
                    row = [q.step, q.time]
                    if model.ndof > 1:
                        row.extend([q.x, q.velocity_x])
                    row.extend([q.y, q.velocity])
                    if model.ndof == 3:
                        row.extend([q.angle, q.omega])
                    if forces:
                        loads = model.reaction()
                        row.extend([loads["reaction_x"], loads["reaction_y"]])
                        if model.ndof == 3:
                            row.append(loads["torque"])
                    if not np.isfinite(row).all():
                        raise FloatingPointError(f"Non-finite sample at step {index}")
                    writer.writerow(row)

                state, cost, g = model.rollout(
                    actions,
                    feedback=self.feedback,
                    gradient=self.gradient,
                    checkpoint_interval=self.checkpoint_interval,
                    observer=observe,
                )
            report = dict(
                version=version("warp-fsi"),
                device=str(model.device),
                hardware=model.device.name,
                warp=wp.__version__,
                backend=model.xp.__name__,
                backend_version=model.xp.__version__,
                start_step=start,
                state=asdict(state),
                cost=cost,
                diagnostics=model.diagnostics(),
            )
            if model.mode in ("fixed", "coupled", "prescribed"):
                report["wall_slip"] = model.wall_slip()
            if model.mode == "fixed" and model.inlet:
                report["wake"] = model.wake()
            if g is not None:
                np.save(folder / "gradient.npy", g, allow_pickle=False)
                if model.ndof > 1:
                    report["axis_derivatives"] = g.sum(axis=0).tolist()
                elif not isinstance(self.actions, list):
                    report["shared_derivative"] = float(g.sum())
            model.save(folder / "state.npz")
            (folder / "summary.json").write_text(_json(report), encoding="utf8")
            folder.rename(target)
        return report
