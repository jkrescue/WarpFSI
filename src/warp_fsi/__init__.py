"""Native Warp operators with optional reference simulations."""

from typing import TYPE_CHECKING

from . import flow, ibm, structure
from ._replay import checkpointed
from ._step import coupled_step

if TYPE_CHECKING:
    from .case import Case
    from .solver import PlanarState, RigidState, Solver, State

__all__ = [
    "checkpointed",
    "coupled_step",
    "flow",
    "structure",
    "ibm",
    "Case",
    "Solver",
    "State",
    "PlanarState",
    "RigidState",
]


def __getattr__(name):
    # A kernel-only application has no reason to import the reference solver.
    if name == "Case":
        from .case import Case

        return Case
    if name in ("Solver", "State", "PlanarState", "RigidState"):
        from . import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
