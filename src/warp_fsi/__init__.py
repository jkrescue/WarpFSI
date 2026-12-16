"""Native Warp operators with optional reference simulations."""

from typing import TYPE_CHECKING

from . import ibm

if TYPE_CHECKING:
    from .case import Case
    from .solver import Solver, State

__all__ = ["ibm", "Case", "Solver", "State"]


def __getattr__(name):
    # A kernel-only application has no reason to import the reference solver.
    if name == "Case":
        from .case import Case

        return Case
    if name in ("Solver", "State"):
        from . import solver

        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
