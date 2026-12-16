"""Plot a completed planar run without loading Warp or a GUI."""

import argparse
import json
from pathlib import Path

import numpy as np


def vorticity(u):
    """Unit MAC grid. Compute curl at interior x vertices with periodic y."""
    return np.diff(u[1], axis=0) - (u[0, 1:] - np.roll(u[0, 1:], 1, axis=1))


def plot(run, output):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    cfg = json.loads((run / "case.json").read_text())["solver"]
    if cfg.get("axes") != "xy" or not cfg.get("inlet"):
        raise ValueError("Use the planar preset with a uniform inlet")
    history = np.genfromtxt(run / "history.csv", delimiter=",", names=True, ndmin=1)
    with np.load(run / "state.npz", allow_pickle=False) as data:
        if data["step"].item() != history["step"][-1]:
            raise ValueError("History and checkpoint must end at the same step")
        d = cfg["diameter"]
        n = cfg["n"]
        curl = vorticity(data["u"]) * d / 0.1
        x, y = data["q"][:, 0] / d
    t = history["time"] * 0.1 / d
    bg = "#0c1728"
    ink = "#dce9f5"
    fig = Figure(figsize=(12, 3.35), facecolor=bg)
    wake = fig.add_axes([0.015, 0.17, 0.595, 0.65])
    trace = fig.add_axes([0.683, 0.24, 0.296, 0.54])
    cmap = LinearSegmentedColormap.from_list(
        "wake", ["#c5faff", "#24baff", "#1468c6", bg, "#bb375b", "#ff8158", "#ffe4b0"]
    )
    # Vertex (i,j) is at ((i-n/2)/D,(j-n/2)/D) for i=1,...,n-1.
    extent = np.array([0.5 - n / 2, n / 2 - 0.5, -0.5 - n / 2, n / 2 - 0.5]) / d
    im = wake.imshow(
        curl.T,
        extent=extent,
        origin="lower",
        cmap=cmap,
        vmin=-3,
        vmax=3,
        interpolation="bilinear",
    )
    wake.add_patch(Circle((x, y), 0.5, color=ink))
    wake.set(xlim=(-2.3, min(7.3, extent[1])), ylim=(-1.65, 2.1))
    wake.set_axis_off()
    fig.text(0.03, 0.88, "Cylinder wake", fontsize=14, weight="bold", color=ink)
    fig.text(
        0.202, 0.88, f"Re = {cfg['reynolds']:g}     ·     tU/D = {t[-1]:g}", color=ink
    )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.08, 0.09, 0.18, 0.028]),
        orientation="horizontal",
        ticks=[-3, 0, 3],
        extend="both",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=ink, length=0, labelsize=9)
    fig.text(0.29, 0.09, "Vorticity   ωD/U", color=ink)
    fig.text(
        0.683, 0.88, "Transverse displacement", fontsize=14, weight="bold", color=ink
    )
    trace.set_facecolor(bg)
    trace.plot(t, history["y"] / d, color="#7be1c3", lw=1.45)
    trace.set(xlabel="Time   tU/D", ylabel="y/D")
    trace.margins(x=0, y=0.12)
    trace.grid(color="#2b405a", lw=0.7)
    trace.spines[:].set_visible(False)
    trace.tick_params(colors=ink, length=0, pad=6)
    for ax in (trace.xaxis, trace.yaxis):
        ax.label.set_color(ink)
    with output.open("xb") as f:
        fig.savefig(f, dpi=160, format="png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.run, args.output)
