# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render a phase cycle from the tandem IBM example."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import get_data_path
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

from warp.examples.ibm.example_tandem import CHORD, FRAMES, PERIOD, RE, SPEED, N

WIDTH, HEIGHT = 1200, 456
BG = "#071323"
MINT = "#72ffe1"
INK = "#eef8ff"
MUTED = "#a0b9cf"
CMAP = LinearSegmentedColormap.from_list(
    "wake",
    [
        "#d0fffc",
        "#33e1fc",
        "#147ee8",
        "#3942a1",
        BG,
        "#862255",
        "#ef434e",
        "#ff913b",
        "#fff6a4",
    ],
)


def streamlets(draw, u):
    """Short instantaneous streamlines on the cell-centred velocity field."""
    vel = (u + np.stack([np.roll(u[k], -1, axis=k) for k in range(2)])) / 2
    x, y = np.mgrid[13:405:9, N // 2 - 53 : N // 2 + 54 : 6].reshape(2, -1).astype(float)
    x, y = np.array([x, y]) + np.random.default_rng(5).uniform(-2, 2, (2, len(x)))
    for j in range(5):
        a, b = (x - 0.5).astype(int), (y - 0.5).astype(int)
        dx, dy = x - a - 0.5, y - b - 0.5
        vx, vy = (1 - dy) * ((1 - dx) * vel[:, a, b] + dx * vel[:, a + 1, b]) + dy * (
            (1 - dx) * vel[:, a, b + 1] + dx * vel[:, a + 1, b + 1]
        )
        xx, yy = x + vx * 8, y + vy * 8
        pixels = np.stack(
            [
                3 * (x - 10) + 1,
                228 - 3 * (y - N / 2),
                3 * (xx - 10) + 1,
                228 - 3 * (yy - N / 2),
            ],
            axis=1,
        )
        for line in pixels:
            draw.line(tuple(line), (182, 222, 255, 18 + 10 * j))
        x, y = xx, yy


def frame(u, points, step):
    curl = (np.diff(u[1], axis=0) - (u[0, 1:] - np.roll(u[0, 1:], 1, axis=1))) * CHORD / SPEED
    # The first vertex of curl is at (1,0). Crop around the midplane.
    field = curl[9:409, N // 2 - 64 : N // 2 + 65].T[::-1]
    pixels = Image.fromarray(field.astype("f")).resize((WIDTH, 387), Image.Resampling.BICUBIC)
    color = CMAP(0.5 + np.asarray(pixels) / 40, bytes=True)[:, :, :3]
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    img.paste(Image.fromarray(color), (0, 35))
    draw = ImageDraw.Draw(img, "RGBA")
    for x in range(1, WIDTH, 15):
        draw.line((x, 60, x, 396), (130, 195, 238, round(30 * np.exp(-x / 400))))
    for y in range(63, 397, 15):
        for x in range(1, WIDTH, 15):
            draw.line((x, y, x + 14, y), (130, 195, 238, round(30 * np.exp(-x / 400))))
    for y in range(35):
        for row in (35 + y, 421 - y):
            draw.line((0, row, WIDTH, row), (7, 19, 35, round(255 * (1 - y / 34))))
    streamlets(draw, u)
    # Supersample the contours and show every second Lagrangian marker.
    overlay = Image.new("RGBA", (2 * WIDTH, 2 * HEIGHT))
    d = ImageDraw.Draw(overlay)
    for body in np.split(points, 2):
        xy = (body - [10, N / 2]) * [6, -6] + [2, 456]
        d.polygon(list(map(tuple, xy)), fill="#092034", outline=INK, width=2)
        for x, y in xy[::2]:
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill=MINT, outline=BG, width=1)
    layer = overlay.resize(img.size, Image.Resampling.LANCZOS)
    img.paste(layer, mask=layer)

    def label(x, y, text, size, color=INK, font="DejaVuSans"):
        path = Path(get_data_path()) / "fonts/ttf" / f"{font}.ttf"
        draw.text((x, y), text, font=ImageFont.truetype(path, size), fill=color, anchor="lm")

    label(28, 32, "Tandem hydrofoils", 26, INK, "DejaVuSans-Bold")
    label(318, 33, "IMMERSED BOUNDARY METHOD", 15, MINT, "DejaVuSansMono")
    label(
        868,
        33,
        f"Re = {RE}    ·    phase {int(step % PERIOD * 360 / PERIOD):03d}°",
        18,
        MUTED,
        "DejaVuSansMono",
    )
    for x in range(32, 74, 10):
        draw.ellipse((x - 2, 424, x + 2, 428), fill=MINT)
    label(93, 426, "IBM markers", 17)
    label(245, 426, "Prescribed heave + pitch", 17, MUTED)
    label(764, 426, "Vorticity  ωc/U", 17)
    label(920, 426, "-20", 16, MUTED)
    for i in range(160):
        draw.line((962 + i, 421, 962 + i, 431), tuple(CMAP(i / 159, bytes=True)[:3]))
    label(1131, 426, "+20", 16, MUTED)
    return img


def render(folder, output):
    """Use one palette for the whole loop to keep static labels stable."""
    frames = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as data:
            image = frame(data["u"], data["points"], int(data["step"]))
            if not frames:
                palette = image.quantize(colors=256)
            frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    if len(frames) != FRAMES:
        raise ValueError("Expected one complete cycle")
    with output.open("xb") as f:
        frames[0].save(
            f,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=70,
            loop=0,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.folder, args.output)
