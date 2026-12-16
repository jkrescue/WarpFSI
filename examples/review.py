"""Inspect the archived GB10 traces without launching simulations."""

import argparse
import json
from pathlib import Path

import numpy as np


def frequency(t, x):
    """Cycle-average frequency from interpolated upward zero crossings."""
    k = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    if len(k) < 3:
        raise ValueError("Insufficient complete cycles")
    crossings = t[k] - x[k] * np.diff(t)[k] / np.diff(x)[k]
    return float(1 / np.mean(np.diff(crossings)))


def summary(data):
    out = {}
    for key in ["wake", "coarse", "wide", "fine", "half"]:
        r = data[key]
        cd = float(r["cd"][-1])
        length = float(r["recirculation"][-1])
        out[key] = dict(
            cd=cd,
            length=length,
            cd_error_pct=100 * (cd / 1.57 - 1),
            length_error_pct=100 * (length / 2.25 - 1),
            cd_change_last_5_pct=100 * (cd / r["cd"][-6] - 1),
        )
    for key in ["re100", "re100fine", "re100high"]:
        r = data[key]
        r = r[(r["t"] >= 90) & (r["t"] <= 150.0001)]
        st = frequency(r["t"], r["cl"])
        cd = float(r["cd"].mean())
        out[key] = dict(
            cd=cd,
            cd_error_pct=100 * (cd / 1.4 - 1),
            st=st,
            st_error_pct=100 * (st / 0.166 - 1),
            lift_rms=float(np.sqrt(np.mean(r["cl"] ** 2))),
        )
    for key in ["forced", "free", "feedback", "ur4", "ur9", "ur4long", "ur4check"]:
        r = data[key]
        r = r[len(r) // 2 :]
        y = r["y"]
        out[key] = dict(
            rms=float(np.sqrt(np.mean(y * y))),
            peak=float(max(abs(y))),
            peak_slip=float(max(r["slip"])),
        )
        first, second = np.array_split(y, 2)
        out[key]["window_rms_ratio"] = float(
            np.sqrt(np.mean(second**2) / np.mean(first**2))
        )
        if key == "forced":
            phase = 2 * np.pi * r["t"] / 6
            out[key]["motion_error"] = float(max(abs(y - 0.1 * np.sin(phase))))
            a, b = np.linalg.lstsq(
                np.stack([np.sin(phase), np.cos(phase)], axis=1),
                r["reaction"],
                rcond=None,
            )[0]
            out[key]["raw_reaction_phase_deg"] = float(np.degrees(np.arctan2(b, a)))
        else:
            out[key]["frequency"] = frequency(r["t"], y)
            out[key]["amplitude"] = float(np.sqrt(2) * out[key]["rms"])
            out[key]["force_rms"] = float(np.sqrt(np.mean(r["action"] ** 2)))
    out["rms_change_pct"] = 100 * (out["feedback"]["rms"] / out["free"]["rms"] - 1)
    return out


def discretization(data):
    """Compare wake and free-motion traces at their matched end times."""
    out = {}
    for name in data:
        rows = data[name]
        if name == "free":
            tail = rows[len(rows) // 2 :]
            y = tail["y"]
            a, b = np.array_split(y, 2)
            out[name] = dict(
                rms=float(np.sqrt(np.mean(y * y))),
                frequency=frequency(tail["t"], y),
                peak_slip=float(tail["slip"].max()),
                window_rms_ratio=float(np.sqrt(np.mean(b * b) / np.mean(a * a))),
            )
        else:
            out[name] = {
                key: float(rows[key][-1])
                for key in ("t", "cd", "recirculation", "slip")
            }
    return out


def plot(data, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    drag, lift, forced, free = axes.flat
    for key, d in [("coarse", 12), ("wide", 16), ("fine", 24)]:
        r = data[key]
        drag.plot(r["t"], r["cd"], label=f"D = {d} cells")
    drag.axhline(1.57, color="gray", ls="--", label="Reference 1.57")
    drag.set(
        title="Steady wake  /  Re 40", ylabel="Drag coefficient", ylim=(1.45, 2.15)
    )
    r = data["re100high"]
    lift.plot(r["t"], r["cl"], color="#007f73", label="Lift")
    lift.axvspan(90, 150, color="#007f73", alpha=0.08, label="Analysis window")
    lift.set(title="Vortex shedding  /  Re 100", ylabel="Lift coefficient")
    r = data["forced"]
    forced.plot(r["t"], r["reaction"], label="Raw IBM reaction", color="#9d5521")
    forced.set(title="Prescribed motion  /  Re 100", ylabel="Lattice force")
    for key in ["free", "feedback"]:
        r = data[key]
        free.plot(r["t"], r["y"], label=key.capitalize())
    free.set(title="Transverse response  /  Re 100, Ur 6", ylabel="y / D")
    for ax in axes.flat:
        ax.set_xlabel("t U / D")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.16)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plot", type=Path)
    p.add_argument("--discretization", action="store_true")
    a = p.parse_args()
    if a.discretization:
        if a.plot:
            p.error("--plot requires the original validation traces")
        with np.load(
            Path(__file__).resolve().parents[1] / "results/v05/traces.npz"
        ) as data:
            print(json.dumps(discretization(data), indent=2, allow_nan=False))
        raise SystemExit
    with np.load(
        Path(__file__).resolve().parents[1] / "results/validation/traces.npz"
    ) as data:
        print(json.dumps(summary(data), indent=2, allow_nan=False))
        if a.plot:
            plot(data, a.plot)
