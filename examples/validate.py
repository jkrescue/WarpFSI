"""Tiered cylinder benchmarks. Run python -m examples.validate --level 1."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import warp as wp

from examples import loads, motion, vortex, wake
from examples.review import frequency
from warp_fsi import Case, Solver
from warp_fsi.device import resolve

# Experimental values and measurement definitions are cited in WarpFSI.md.
WAKE_LENGTH = {20: 0.93, 40: 2.13}
ST = 0.164
GRIDS = [(20, 288, 12), (40, 192, 8), (40, 288, 12), (40, 384, 16), (40, 384, 12)]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def compare(value, reference):
    return dict(
        value=float(value), reference=reference, error_pct=100 * (value / reference - 1)
    )


def analytic(device):
    error = [vortex.decay(n, device) for n in (32, 64, 128)]
    return dict(
        n=[32, 64, 128], relative_l2=error, order=(-np.diff(np.log2(error))).tolist()
    )


def fixed(rows, re, n, d):
    end = 60 if re in WAKE_LENGTH else 160
    if (
        re not in (*WAKE_LENGTH, 100)
        or len(rows) != end * 5
        or not np.allclose(
            [row["t"] for row in rows], np.arange(1, end * 5 + 1) / 5, rtol=0, atol=1e-8
        )
    ):
        raise ValueError(
            "Expected a complete fixed-cylinder trace sampled every 0.2 D/U"
        )
    last = rows[-1]
    result = dict(
        re=re, n=n, diameter=d, slip=last["slip"], max_div=max(r["div"] for r in rows)
    )
    if re in WAKE_LENGTH:
        result.update(
            length=compare(last["recirculation"], WAKE_LENGTH[re]),
            cd=last["cd"],
            length_change_5D=last["recirculation"] - rows[-26]["recirculation"],
        )
    else:
        tail = [r for r in rows if r["t"] > 80]
        t, cl, cd = (np.array([r[key] for r in tail]) for key in ("t", "cl", "cd"))
        result.update(
            st=compare(frequency(t, cl), ST),
            mean_cd=float(cd.mean()),
            lift_rms=rms(cl),
            lift_rms_ratio=rms(cl[len(cl) // 2 :]) / rms(cl[: len(cl) // 2]),
        )
    return result


def stationary(device, re, n, d):
    rows = list(
        wake.trace(
            device=device,
            n=n,
            diameter=d,
            re=re,
            interpolation="cubic",
            periods=160 if re == 100 else 60,
            samples=5,
        )
    )
    return fixed(rows, re, n, d)


def response(rows, ur):
    """Measure the body and wake independently on the same time window."""
    tail = [r for r in rows if 72 < r["t"] <= 144 + 1e-8]
    t, y, v = (np.array([r[key] for r in tail]) for key in ("t", "y", "wake_v"))
    if (
        len(t) < 2
        or t[0] > 72.21
        or t[-1] < 143.79
        or not np.allclose(np.diff(t), ur / 50, atol=1e-8, rtol=0)
    ):
        raise ValueError("Incomplete vibration window")
    body = frequency(t, y)
    probe = frequency(t, v)
    return dict(
        ur=ur,
        amplitude=float(np.sqrt(2) * rms(y)),
        body_st=body,
        wake_st=probe,
        f_over_fn=body * ur,
        wake_over_body=probe / body,
        rms_ratio=rms(y[t > 108]) / rms(y[t <= 108]),
        peak_slip=max(r["slip"] for r in tail),
        max_div=max(r["div"] for r in rows),
    )


def sweep(device, ur, *, advection="advective", spacing=1.5):
    return response(
        list(
            motion.trace(
                "free",
                device,
                ur=ur,
                cycles=(144 + ur - 1) // ur,
                interpolation="cubic",
                probe=True,
                advection=advection,
                spacing=spacing,
            )
        ),
        ur,
    )


def control(device, *, blocks=600, stride=18, planar=False):
    """Compare sample-and-hold policies from one common developed wake."""
    from warp_fsi.hydro import make_env

    cfg = Case.preset("planar" if planar else "free").solver
    cfg["interpolation"] = "cubic"
    gain = 0.4 * np.sqrt(cfg["mass"] * cfg["stiffness"] / 2)
    with (
        TemporaryDirectory() as root,
        make_env(**cfg, device=device, substeps=stride, horizon=2 * blocks) as env,
    ):
        env.reset()
        s = env.flow.solver
        s.rollout(np.zeros((blocks * stride, 2) if planar else blocks * stride))
        path = Path(root) / "wake.npz"
        s.save(path)
        report = dict(blocks=blocks, stride=stride, gain=float(gain))
        for name, k in (("free", 0.0), ("feedback", gain)):
            env.reset()
            obs = env.load(path)
            positions, actions = [], []
            work = cost = 0.0
            for i in range(blocks):
                action = np.clip(-k * obs[1::2], -1, 1)
                prev = obs[::2]
                obs, reward, done, truncated, _ = env.step(action)
                if done or truncated != (i == blocks - 1):
                    raise RuntimeError("Unexpected episode boundary")
                actions.append(action)
                positions.append(obs[::2] / cfg["diameter"])
                work += action @ (obs[::2] - prev)
                cost -= reward
            positions = np.array(positions)
            y = positions[:, -1]
            metrics = dict(
                net_work=float(work),
                cost=float(cost),
                max_div=s.diagnostics()["max_div"],
            )
            if planar:
                x = positions[:, 0]
                metrics.update(
                    mean_x_D=float(x.mean()), rms_x_D=rms(x - x.mean()), rms_y_D=rms(y)
                )
            else:
                metrics.update(y_rms=rms(y), action_rms=rms(actions))
            report[name] = metrics
        if not planar:
            report["reduction_pct"] = 100 * (
                1 - report["feedback"]["y_rms"] / report["free"]["y_rms"]
            )
        return report


def gain_gradient(device, advection, spacing, *, warmup=10800, steps=900):
    """One gain shared by every step, with a fixed uncontrolled initial wake."""
    cfg = Case.preset("free").solver
    gain = 0.4 * np.sqrt(cfg["mass"] * cfg["stiffness"] / 2)
    s = Solver(
        **cfg,
        device=device,
        interpolation="cubic",
        advection=advection,
        marker_spacing=spacing,
    )
    with TemporaryDirectory() as folder:
        path = Path(folder) / "start.npz"
        s.rollout(np.zeros(warmup))
        s.save(path)
        _, loss, g = s.rollout(
            np.full(steps, gain), feedback=True, gradient=True, checkpoint_interval=16
        )

        def evaluate(k):
            s.load(path)
            return s.rollout(np.full(steps, k), feedback=True)[1]

        fd = [(evaluate(gain + h) - evaluate(gain - h)) / (2 * h) for h in (1e-4, 5e-5)]
        return dict(
            steps=steps,
            warmup=warmup,
            gain=float(gain),
            cost=loss,
            adjoint=float(g.sum()),
            central=fd,
        )


def moving_cylinder(device):
    """Factorial free response plus detailed checks for the two endpoints."""
    report = []
    for advection in ("advective", "conservative"):
        for spacing in (1.5, 0.75):
            row = dict(
                advection=advection,
                spacing=spacing,
                free=sweep(device, 6, advection=advection, spacing=spacing),
            )
            if (advection, spacing) in (("advective", 1.5), ("conservative", 0.75)):
                row["forced"] = loads.oscillating(device, advection, spacing)
                row["feedback"] = gain_gradient(device, advection, spacing)
            report.append(row)
    return report


def planar_summary(folder, ur):
    """Use the second half of the planar preset in convective units."""
    history = np.genfromtxt(folder / "history.csv", names=True, delimiter=",")
    report = json.loads((folder / "summary.json").read_text())
    diameter = json.loads((folder / "case.json").read_text())["solver"]["diameter"]
    t = history["time"] / (10 * diameter)
    window = t > t[-1] - 72
    x, y = history["x"][window] / diameter, history["y"][window] / diameter
    dx = x - x.mean()
    spectrum = np.abs(np.fft.rfft(dx * np.hanning(len(dx))))
    return dict(
        ur=ur,
        end_time=float(t[-1]),
        peak_x_D_U=float((1 + np.argmax(spectrum[1:])) / 72),
        mean_x_D=float(x.mean()),
        rms_x_D=rms(dx),
        rms_y_D=rms(y),
        fx_D_U=frequency(t[window], dx),
        fy_D_U=frequency(t[window], y),
        final_slip=report["wall_slip"]["total"],
        final_max_div=report["diagnostics"]["max_div"],
    )


def planar(device):
    case = Case.preset("planar")
    result = []
    with TemporaryDirectory() as root:
        for ur in (4, 6, 8):
            folder = Path(root) / str(ur)
            cfg = case.solver | dict(stiffness=case.solver["stiffness"] * (6 / ur) ** 2)
            run = replace(case, solver=cfg)
            run.run(folder, device=device)
            result.append(planar_summary(folder, ur))
            if ur == 8:
                extended = Path(root) / "extended"
                run.run(extended, device=device, restart=folder / "state.npz")
                result.append(planar_summary(extended, ur))
    return result


def refined_case(diameter, dt):
    """Keep Re, reduced velocity, mass ratio and 16D box fixed."""
    case = Case.preset("planar")
    ratio = diameter / 12
    stride = round(1.2 * diameter / dt)
    cfg = case.solver | dict(
        n=16 * diameter,
        diameter=diameter,
        dt=dt,
        mass=case.solver["mass"] * ratio**2,
        initial=[[0.0, 0.0], [0.05 * diameter, 0.0]],
    )
    return replace(case, solver=cfg, steps=stride * 1200, sample_every=stride)


def refinement(device):
    rows = []
    with TemporaryDirectory() as root:
        for i, (d, dt) in enumerate(((8, 0.8), (12, 0.8), (16, 0.8), (12, 0.4))):
            folder = Path(root) / str(i)
            refined_case(d, dt).run(folder, device=device)
            rows.append(dict(diameter=d, dt=dt, **planar_summary(folder, 6)))
    return rows


def spin(device):
    case = Case.preset("spin")
    with TemporaryDirectory() as root:
        folder = Path(root) / "spin"
        report = case.run(folder, device=device)
        return dict(
            steps=case.steps,
            initial_omega=case.solver["initial"][2][1],
            final_omega=report["state"]["omega"],
            angle=report["state"]["angle"],
            final_slip=report["wall_slip"]["total"],
            final_torque=report["diagnostics"]["torque"],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--level",
        choices=["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "all"],
        required=True,
    )
    args = p.parse_args()
    if hasattr(wp.config, "log_level"):
        wp.config.log_level = wp.LOG_WARNING
    else:
        wp.config.quiet = True
    device = str(resolve(args.device))
    tasks = {
        "analytic": lambda: analytic(device),
        "steady": lambda: [stationary(device, *grid) for grid in GRIDS],
        "shedding": lambda: stationary(device, 100, 288, 12),
        "viv": lambda: [sweep(device, u) for u in range(3, 11)],
        "control": lambda: control(device),
        "moving_cylinder": lambda: moving_cylinder(device),
        "planar": lambda: planar(device),
        "refinement": lambda: refinement(device),
        "planar_control": lambda: control(device, planar=True),
        "spin": lambda: spin(device),
    }
    if args.level == "all":
        report = dict(
            hardware=wp.get_device(device).name,
            warp=wp.__version__,
            interpolation="cubic",
        )
        for name, task in tasks.items():
            report[name] = task()
    else:
        report = list(tasks.values())[int(args.level) - 1]()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
