# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render notebook previews from Warp simulations. Run from the checkout root."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

import warp as wp
import warp.ibm
from warp.examples.ibm import (
    example_coast,
    example_cylinder,
    example_damping,
    example_identify,
    example_mixer,
    example_shape,
    example_spin,
    example_support,
    example_tandem,
    example_torus,
    plot_tandem,
)

ROOT = Path(__file__).resolve().parent / "assets"
BG, WHITE, CYAN, GOLD, PINK = "#0b182a", "#eef5ff", "#4fe1d1", "#ffbd65", "#ff7a95"
VORT = mpl.colors.LinearSegmentedColormap.from_list(
    "curl", ["#a7ffff", "#13b3e6", "#16548e", BG, "#963555", "#ff744f", "#fff4af"]
)
NAMES = (
    "",
    "Marker transfer",
    "Cylinder wake",
    "Pitch and heave",
    "Vortex-induced vibration",
    "Tandem foils",
    "Equal-area shape design",
    "Disk control",
    "Parameter recovery",
    "Slotted screen",
    "Baffled mixer",
    "Tilted torus",
    "Spin inference",
    "Free rotor",
    "Support design",
)


def panel(case, subtitle):
    fig = Figure(figsize=(5.4, 3.2), dpi=100, facecolor=BG)
    FigureCanvasAgg(fig)
    fig.text(0.04, 0.9, f"{case:02}", color=CYAN, weight="bold", size=13)
    fig.text(0.11, 0.9, NAMES[case], color=WHITE, weight="bold", size=13)
    fig.text(0.04, 0.825, subtitle, color="#b6cae1", size=9)
    return fig


def frame(fig):
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    return Image.fromarray(rgb).quantize(colors=128, method=Image.Quantize.FASTOCTREE)


def save(case, frames, ms=100):
    path = ROOT / "animations" / f"{case:02}.gif"
    path.parent.mkdir(exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=ms, optimize=True)
    print(path, len(frames), flush=True)


def axis(fig, box):
    ax = fig.add_axes(box, facecolor=BG)
    ax.tick_params(colors="#a9c3db", labelsize=8, length=0, pad=5)
    ax.spines[:].set_visible(False)
    ax.grid(color="#263d56", linewidth=0.6)
    return ax


def traces(case, x, series, units, xlabel, *, log=False, ms=110):
    fig = panel(case, units)
    ax = axis(fig, [0.14, 0.18, 0.81, 0.49])
    ax.set_xlabel(xlabel, color=WHITE, size=9)
    if log:
        ax.set_yscale("log")
    curves = []
    for (label, y), color in zip(series, [CYAN, GOLD, PINK], strict=False):
        if not np.isfinite(y).all():
            raise ValueError("Invalid response")
        (line,) = ax.plot(x, y, lw=2, color=color, label=label)
        (dot,) = ax.plot([], [], "o", ms=5, color=color)
        curves.append((line, dot, y))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False, labelcolor=WHITE, fontsize=8)
    ax.autoscale_view()
    ax.set_autoscale_on(False)
    frames = []
    for end in np.linspace(1, len(x), min(48, len(x)), dtype=int):
        for line, dot, y in curves:
            line.set_data(x[:end], y[:end])
            dot.set_data(x[end - 1 : end], y[end - 1 : end])
        frames.append(frame(fig))
    save(case, frames, ms)


def curl(u):
    """MAC curl at grid corners. Inlet cases crop the wrapped x edge."""
    v, w = u
    return w - np.roll(w, 1, axis=0) - v + np.roll(v, 1, axis=1)


def fields(case, records, limit, unit, *, positive=False, labels=(), signal=None):
    fig = panel(case, unit)
    if signal is not None:
        axes = [fig.add_axes([0.025, 0.31, 0.95, 0.48])]
        strip = axis(fig, [0.14, 0.15, 0.81, 0.135])
        strip.set(xticks=[], ylim=(-1.1 * max(abs(signal)), 1.1 * max(abs(signal))))
        strip.set_ylabel("Cₗ" if case == 2 else "y / D", color=WHITE, rotation=0, labelpad=12)
        strip.plot(signal, color=CYAN, lw=1.6)
        (pointer,) = strip.plot([], [], "o", ms=5, color=GOLD)
    elif labels:
        axes = [fig.add_axes([0.025 + i * 0.5, 0.12, 0.45, 0.59]) for i in range(2)]
        for i, title in enumerate(labels):
            fig.text(0.25 + 0.5 * i, 0.735, title, ha="center", size=9, weight="bold", color=CYAN if i == 0 else GOLD)
    else:
        axes = [fig.add_axes([0.025, 0.12, 0.95, 0.66])]
    norm = mpl.colors.Normalize(0 if positive else -limit, limit)
    cmap = "viridis" if positive else VORT
    scale = fig.add_axes([0.08, 0.076, 0.48, 0.026])
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm, cmap),
        cax=scale,
        orientation="horizontal",
        ticks=[norm.vmin, (norm.vmin + limit) / 2, limit],
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=WHITE, length=0, labelsize=8, pad=2)
    label = fig.text(0.94, 0.048, "", color=WHITE, ha="right", size=10)
    frames = []
    for index, (text, z, points) in enumerate(records):
        if signal is not None:
            pointer.set_data([index], [signal[index]])
        pairs = zip(z, points, strict=True) if labels else [(z, points)]
        for ax, (field, markers) in zip(axes, pairs, strict=True):
            if not np.isfinite(field).all():
                raise ValueError("Nonfinite field")
            ax.clear()
            ax.set_axis_off()
            ax.imshow(field.T, origin="lower", interpolation="bilinear", norm=norm, cmap=cmap)
            if markers is not None:
                ax.scatter(*markers.T, s=2, color=WHITE, linewidths=0)
            ax.set(xlim=(-0.5, len(field) - 0.5), ylim=(-0.5, field.shape[1] - 0.5))
        label.set_text(text)
        frames.append(frame(fig))
    save(case, frames)


def cylinder(case):
    theta = np.linspace(0, 2 * np.pi, 100)
    ring = 8 * np.column_stack((np.cos(theta), np.sin(theta)))
    snapshots = []
    signal = []

    def capture(row, u):
        if row[0] > 108 and round(row[0] * 20) % 5 == 0:
            signal.append(row[2 if case == 2 else 3])
            snapshots.append(
                (f"tU/D = {row[0]:.2f}", curl(u.numpy())[1:-1, 90:166] * 160, ring + np.array([63, 38 + 16 * row[3]]))
            )

    example_cylinder.simulate(reduced_velocity=6.0 if case == 4 else None, on_sample=capture)
    fields(
        case,
        snapshots,
        4,
        "Vorticity  ωD/U    ·    Re 100    ·    " + ("fixed" if case == 2 else "spring support, Ur = 6"),
        signal=np.array(signal),
    )


def foils(case):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        example_tandem.simulate(
            folder, "cuda:0", cycles=4 if case == 3 else 8, bodies=1 if case == 3 else 2, verbose=False
        )
        if case == 5:
            plot_tandem.render(folder, ROOT / "tandem.gif")
            return

        def snapshots():
            for p in sorted(folder.glob("*.npz")):
                with np.load(p) as data:
                    phase = float(data["step"]) / example_tandem.PERIOD - 3
                    yield (
                        f"Cycle 4   ·   {phase:.2f} T",
                        curl(data["u"])[1:396, 138:310] * example_tandem.CHORD / example_tandem.SPEED,
                        data["points"] - [1, 138],
                    )

        fields(case, snapshots(), 5, "NACA 0018    ·    vorticity  ωc/U    ·    Re 200")


def tank_run(case, modified):
    n = 192
    if case == 9:
        i, j = np.indices((n, n))

        def core(y):
            w = np.exp(-((i - 54) ** 2 + (j - y) ** 2) / 49)
            return 10 * w / w.sum()

        k2 = 4 * np.sin(np.pi * np.fft.fftfreq(n)) ** 2
        symbol = k2[:, None] + k2[None, :]
        symbol[0, 0] = 1
        psi = np.fft.ifft2(np.fft.fft2(core(108) - core(84)) / symbol).real
        initial = np.stack((np.roll(psi, -1, axis=1) - psi, psi - np.roll(psi, -1, axis=0)))
        y = np.arange(32, 160) + 0.5
        points = np.column_stack((np.full_like(y, 96), y))
        if modified:
            points = points[abs(y - 96) > 16]
        flow = example_mixer.PeriodicFlow(initial, len(points), 0.015)
        flow.points.assign(points)
        flow.target.zero_()
    else:
        wall = example_mixer.vessel(modified)
        flow = example_mixer.PeriodicFlow(np.zeros((2, n, n)), 128 + len(wall), 0.06)
    records = []
    for step in range(1, 1201):
        if case == 10:
            omega = 2 * np.pi / 1200
            rotor = example_mixer.blades(4, 36, omega * step)
            points = np.vstack((rotor, wall)) + 96
            target = np.zeros_like(points)
            target[: len(rotor)] = omega * np.column_stack((-rotor[:, 1], rotor[:, 0]))
            flow.points.assign(points)
            flow.target.assign(target)
        flow.step_device()
        if step % 25 == 0:
            if not flow.valid.numpy().all():
                raise ArithmeticError("Incomplete stencil")
            records.append((f"Step {step}", curl(flow.u.numpy())[:, 16:176], points - [0, 16]))
    return records


def paired(left, right):
    for (step, a, x), (other, b, y) in zip(left, right, strict=True):
        if step != other:
            raise ValueError("Mismatched times")
        yield step, (a, b), (x, y)


def tank(case):
    fields(
        case,
        paired(tank_run(case, False), tank_run(case, True)),
        0.025 if case == 9 else 0.05,
        "Signed vorticity    ·    lattice units    ·    common scale",
        labels=("Solid", "Slotted") if case == 9 else ("Smooth", "Baffled"),
    )


def transfer():
    grid = wp.ibm.make_grid_2d()
    field = wp.zeros((2, 32, 16), dtype=wp.float64)
    valid = wp.zeros((1, 2), dtype=wp.int32)
    impulse = wp.array([[1.0, 0.0]], dtype=wp.float64)
    fig = panel(1, "Unit impulse    ·    x-face weights    ·    marker position sweep")
    ax = axis(fig, [0.10, 0.14, 0.83, 0.61])
    ax.set(xlim=(1.5, 9.5), ylim=(1.5, 5.5), aspect="equal", xticks=range(2, 10), yticks=np.arange(1.5, 6, 1))
    i, j = np.indices((8, 5))
    dots = ax.scatter(i + 2, j + 1.5, c=np.zeros(i.size), s=120, cmap="viridis", vmin=0, vmax=1)
    (mark,) = ax.plot([], [], "x", color=GOLD, ms=11, mew=2)
    frames = []
    for x in np.linspace(3, 8, 40):
        y = 3.5 + np.sin(x)
        pos = wp.array([[x, y]], dtype=wp.float64)
        field.zero_()
        wp.launch(wp.ibm.scatter_add_mac2d, pos.shape, [pos, impulse, grid], [field, valid])
        z = field.numpy()[0, 2:10, 1:6].ravel()
        np.testing.assert_allclose(z.sum(), 1.0, atol=1e-12, rtol=0)
        dots.set_array(z)
        dots.set_sizes(40 + 700 * z)
        mark.set_data([x], [y])
        frames.append(frame(fig))
    save(1, frames)


def shape():
    result = example_shape.optimize()
    z, cost = np.asarray(result["history"]).T
    fig = panel(6, "Fixed area    ·    accepted optimizer iterates only")
    ax = fig.add_axes([0.04, 0.12, 0.45, 0.62])
    ax.set(xlim=(-8, 8), ylim=(-8, 8), aspect="equal")
    ax.set_axis_off()
    t = np.linspace(0, 2 * np.pi, 121)
    circle = 4 * np.array([np.cos(t), np.sin(t)])
    ax.plot(*circle, "--", color=WHITE, lw=1)
    (edge,) = ax.plot([], [], color=CYAN, lw=2.5)
    right = axis(fig, [0.6, 0.22, 0.35, 0.46])
    (line,) = right.plot(range(len(cost)), cost / cost[0], "o-", color=GOLD)
    right.set(xticks=range(len(cost)), ylim=(0, 1.1))
    right.set_xlabel("Iteration", color=WHITE)
    right.set_title("Relative cost", color=WHITE, size=10)
    frames = []
    for k, v in enumerate(z):
        edge.set_data(*(circle * np.exp([[v], [-v]])))
        line.set_data(range(k + 1), cost[: k + 1] / cost[0])
        frames.append(frame(fig))
    save(6, frames, 850)


def section_run(case, variant):
    records = []
    if case == 11:
        n = 64
        flow = example_torus.PeriodicFlow(n)
        distance = wp.empty(flow.shape, dtype=wp.vec3d)
        wall = wp.zeros_like(distance)
        wp.launch(example_torus.torus, flow.shape, outputs=[distance])
        u = wp.full(flow.shape, value=wp.vec3d(0.08, 0.0, 0.0), dtype=wp.vec3d)
        t = np.linspace(0, 2 * np.pi, 120)
        a = 0.05 * np.cos(t)
        b = 0.05 * np.sin(t)
        outline = (
            np.vstack([np.column_stack((0.6 * (a + r) + 0.8 * b, 0.8 * (a + r) - 0.6 * b)) for r in (-0.13, 0.13)]) * 64
            + 31.5
        )
        for step in range(1, 129):
            u = flow.step(u, 0.08 * 0.1 * n / 40, distance, wall, variant)
            if step % 4 == 0:
                ux = u.numpy()[..., 0] / 0.08
                section = (ux + np.roll(ux, -1, axis=0))[:, :, 31:33].mean(axis=2) / 2
                records.append((f"Step {step}", section, outline))

    else:
        for step in range(1, 17):
            _, _, u = example_spin.measure(variant, steps=step)
            v = u[..., 1]
            section = (v + np.roll(v, -1, axis=1))[:, :, 15:17].mean(axis=2) / 2
            records.append((f"Step {step}", section, None))
    return records


def volume(case):
    if case == 11:
        fields(
            case,
            paired(section_run(case, 1), section_run(case, 3)),
            1.4,
            "64³ grid    ·    midplane axial velocity  uₓ/U",
            positive=True,
            labels=("One correction", "Three corrections"),
        )
    else:
        fields(
            case,
            paired(section_run(case, -0.08), section_run(case, 0.08)),
            0.08,
            "32³ sphere    ·    midplane y velocity",
            labels=("Wall speed -0.08", "Wall speed +0.08"),
        )


def response(case, folder):
    if case == 7:
        plan = wp.ibm.PressureProjector(48, inlet=True)
        zero = np.zeros((example_damping.STEPS, 2))
        controls = example_damping.optimize(plan)
        curves = [
            (label, example_damping.simulate(plan, a).positions[:, 1])
            for label, a in (("Passive", zero), ("Controlled", controls))
        ]
        traces(
            case,
            np.arange(1, len(zero) + 1) * example_damping.DT,
            curves,
            "Transverse displacement    ·    lattice units",
            "Time",
        )
    elif case == 8:
        fit = example_identify.identify(interval=7, fit_inlet=True)
        loss = np.asarray(fit["loss"])
        traces(
            case,
            np.arange(len(loss)),
            [("Clean observations", loss)],
            "Terminal mismatch    ·    logarithmic scale",
            "BFGS iteration",
            log=True,
            ms=260,
        )
    elif case == 13:
        curves = []
        for label, initial in (("Co-rotating interior", True), ("Still fluid", False)):
            speeds = example_coast.simulate(corotate=initial)[0]
            curves.append((label, speeds / speeds[0]))
        traces(case, np.arange(len(speeds)), curves, "Equatorial speed / initial speed", "Step")
    else:
        curves = []
        for label, name in (("Original", "baseline"), ("Optimized", "candidate"), ("Midpoint", "midpoint")):
            with np.load(folder / f"{name}.npz") as data:
                history = data["history"]
                example_support.assess(history, data["ratios"])
                late = history[history[:, 0] > 660][::10]
                curves.append((label, late[:, 1]))
        traces(case, late[:, 0], curves, "Cylinder displacement  y/D    ·    final 60 convective units", "tU/D")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=int, nargs="+", choices=range(1, 15))
    parser.add_argument("--support", type=Path, default=Path("runs/support"))
    args = parser.parse_args()
    wp.set_device("cuda:0")
    for case in args.cases:
        if case == 1:
            transfer()
        elif case in (2, 4):
            cylinder(case)
        elif case in (3, 5):
            foils(case)
        elif case == 6:
            shape()
        elif case in (9, 10):
            tank(case)
        elif case in (11, 12):
            volume(case)
        else:
            response(case, args.support)


if __name__ == "__main__":
    main()
