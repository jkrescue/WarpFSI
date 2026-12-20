# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the archived annulus comparison with NumPy and Matplotlib."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
SERIES = (
    ("warp_ibm", "Warp-IBM", "#006b61", "o"),
    ("vivsim", "VIVSIM / JAX", "#365ab0", "s"),
    ("xlb", "XLB / Warp", "#ad481b", "^"),
)


def main():
    data = np.genfromtxt(ROOT / "comparison.csv", delimiter=",", names=True, dtype=None, encoding="utf8")
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.8))
    fig.subplots_adjust(left=0.045, right=0.98, top=0.69, bottom=0.26, wspace=0.32)
    fig.text(0.025, 0.91, "Rotating annulus   /   Re = 40", weight="bold", fontsize=16, color="#192d41")
    fig.text(
        0.025,
        0.824,
        "NVIDIA GB10   /   shared GPU   /   19 Dec 2026          ↓ Lower is better in all panels   •   log scale   •   time whiskers show Q1 to Q3",
        color="#465969",
    )
    for ax, (metric, title, scale) in zip(
        axes,
        [
            ("median_s", "Median time (s) ↓", 1),
            ("tangential_l2", "Tangential L2 (%) ↓", 100),
            ("wall_rms", "Wall RMS / U (%) ↓", 100),
            ("torque_bias", "Abs. torque bias (%) ↓", 100),
        ],
        strict=True,
    ):
        for key, label, color, marker in SERIES:
            rows = data[data["solver"] == key]
            np.testing.assert_array_equal(rows["gap"], [32, 64, 128])
            values = rows[metric] * scale
            if metric == "torque_bias":
                values = np.abs(values)
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(metric)
            if metric == "median_s":
                bounds = np.array([values - rows["q1_s"], rows["q3_s"] - values])
                ax.errorbar(range(3), values, yerr=bounds, color=color, fmt="none", capsize=6, capthick=1.3)
            ax.semilogy(range(3), values, label=label, color=color, marker=marker, lw=2.3, ms=7)
        ticks = [0.1, 1, 10, 100] if metric == "median_s" else [0.2, 0.5, 1, 2, 5, 10, 20]
        ax.set_ylim((0.1, 320) if metric == "median_s" else (0.15, 35))
        ax.set_yticks(ticks, [str(tick) for tick in ticks])
        ax.minorticks_off()
        ax.set_title(title, loc="left", size=12, pad=11, weight="bold", color="#192d41")
        ax.set_xticks(range(3), ["192²", "384²", "768²"])
        ax.set_xlim(-0.15, 2.15)
        ax.grid(axis="y", color="#d9e2e9")
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, pad=5, colors="#32465b")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.99, 0.99), ncol=3, frameon=False
    )
    fig.text(
        0.025,
        0.045,
        "In-plane grid size   •   Warp-IBM and VIVSIM: 2D FP64   •   XLB: 3D FP32 slab, 8 physical planes + 8 halo planes",
        color="#465969",
    )
    fig.text(
        0.025,
        0.115,
        "800 / 1,600 / 3,200 steps   •   4 IBM corrections per step   •   6 warm runs per solver and grid   •   adjusted XLB settings",
        color="#465969",
    )
    fig.savefig(ROOT / "comparison.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
