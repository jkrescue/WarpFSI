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
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.21, wspace=0.31)
    fig.text(0.04, 0.91, "Rotating annulus   /   Re = 40", weight="bold", fontsize=16, color="#192d41")
    fig.text(0.04, 0.83, "GB10   •   19 Dec 2026   •   shared GPU   •   logarithmic vertical axes", color="#465969")
    for ax, (metric, title, scale) in zip(
        axes,
        [
            ("median_s", "Warm time (s)", 1),
            ("tangential_l2", "Tangential L2 error (%)", 100),
            ("wall_rms", "Wall velocity RMS error (%)", 100),
        ],
        strict=True,
    ):
        for key, label, color, marker in SERIES:
            rows = data[data["solver"] == key]
            np.testing.assert_array_equal(rows["gap"], [32, 64, 128])
            values = rows[metric] * scale
            if not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError(metric)
            ax.semilogy(range(3), values, label=label, color=color, marker=marker, lw=2.3, ms=7)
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
        0.04,
        0.04,
        "In-plane grid size   •   Warp-IBM and VIVSIM: 2D FP64   •   XLB: 3D FP32 slab, 8 physical planes + 8 halo planes",
        color="#465969",
    )
    fig.savefig(ROOT / "comparison.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
