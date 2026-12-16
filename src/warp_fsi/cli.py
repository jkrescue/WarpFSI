"""Run, validate and benchmark WarpFSI simulations."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import warp as wp

from . import Case, Solver, benchmark


def check(device):
    """Verify the installed backend against a reference and a numerical derivative."""
    case = Case.preset("feedback")
    s = Solver(**case.solver, device=device)

    def evaluate(gain, gradient=False):
        s.reset()
        return s.rollout(
            np.full(case.steps, gain),
            feedback=True,
            gradient=gradient,
            checkpoint_interval=case.checkpoint_interval if gradient else None,
        )

    _, cost, g = evaluate(case.actions, True)
    div = s.diagnostics()["max_div"]
    eps = 1e-4
    fd = (evaluate(case.actions + eps)[1] - evaluate(case.actions - eps)[1]) / (2 * eps)
    if not (
        np.isclose(cost, 1.91204473271, rtol=1e-7, atol=1e-10)
        and np.isclose(g.sum(), fd, rtol=1e-5, atol=1e-10)
        and div < 1e-10
    ):
        raise RuntimeError(
            f"Validation failed: cost={cost}, derivative={g.sum()}, finite difference={fd}, divergence={div}"
        )
    return dict(
        version=version("warp-fsi"),
        device=str(s.device),
        hardware=s.device.name,
        cost=cost,
        derivative=float(g.sum()),
        finite_difference=fd,
        max_div=div,
    )


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    parser = argparse.ArgumentParser(prog="warp-fsi", description=__doc__)
    parser.add_argument("--version", action="version", version=version("warp-fsi"))
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="write an editable JSON case")
    init.add_argument(
        "preset", choices=("feedback", "cylinder", "free", "planar", "spin")
    )
    init.add_argument("path", type=Path)
    run = commands.add_parser("run", help="simulate a JSON case")
    run.add_argument("case", type=Path)
    run.add_argument("--output", type=Path, required=True, help="new run directory")
    run.add_argument("--restart", type=Path, help="previous state.npz")
    verify = commands.add_parser("check", help="test cost, gradient and divergence")
    for sub in (run, verify):
        sub.add_argument(
            "--device", default="cuda:0", help="cuda:0 (default), cuda:N, cpu or auto"
        )
    commands.add_parser("benchmark", help="time the periodic cylinder regression")
    try:
        if args and args[0] == "benchmark":
            return benchmark.main(args[1:])
        if (
            args
            and args[0].startswith("-")
            and args[0] not in ("--version", "--help", "-h")
        ):
            return benchmark.main(args)
        opts = parser.parse_args(args)
        if opts.command == "init":
            Case.preset(opts.preset).save(opts.path)
            return
        if opts.command == "check":
            result = check(opts.device)
        else:
            result = Case.load(opts.case).run(
                opts.output, device=opts.device, restart=opts.restart
            )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        ImportError,
        RuntimeError,
        FloatingPointError,
        BadZipFile,
        EOFError,
    ) as exc:
        parser.error(str(exc))
