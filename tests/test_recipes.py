import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from examples.plot_wake import plot, vorticity
from warp_fsi import Case

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_index():
    books = sorted((ROOT / "examples/notebooks").glob("*.ipynb"))
    assert books
    readme = (ROOT / "README.md").read_text()
    guide = (ROOT / "examples/README.md").read_text()
    for book in books:
        assert str(book.relative_to(ROOT)) in readme
        assert str(book.relative_to(ROOT / "examples")) in guide
        for cell in json.loads(book.read_text())["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                assert cell["outputs"] == [] and cell["execution_count"] is None


def test_mac_curl():
    u = np.zeros((2, 6, 4))
    u[1] = 3 * np.arange(6)[:, None]
    u[0] = np.arange(4)
    np.testing.assert_allclose(vorticity(u), np.tile([6, 2, 2, 2], (5, 1)))


def test_planar_plot(device, tmp_path):
    pytest.importorskip("matplotlib")
    run = tmp_path / "run"
    image = tmp_path / "wake.png"
    replace(Case.preset("planar"), steps=36).run(run, device=device)
    plot(run, image)
    assert image.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(FileExistsError):
        plot(run, image)


def test_tandem_motion():
    from examples.tandem import CHORD, PERIOD, foil, motion

    offsets = foil()
    assert np.ptp(offsets[:, 1]) / CHORD == pytest.approx(0.18, abs=0.001)
    for step in range(0, PERIOD, PERIOD // 12):
        front = motion(step, 0)
        rear = motion(step + PERIOD / 4, 1)
        np.testing.assert_allclose(
            rear - front, [[2.5 * CHORD, 0, 0], [0, 0, 0]], atol=1e-12
        )
        h = 0.01
        rate = (motion(step + h, 0)[0] - motion(step - h, 0)[0]) / (2 * h)
        np.testing.assert_allclose(rate, front[1], atol=1e-10)


def test_tandem_banner():
    image = pytest.importorskip("PIL.Image")
    from examples.tandem import FRAMES

    with image.open(ROOT / "results/validation/tandem.gif") as gif:
        assert gif.n_frames == FRAMES
        assert gif.info["loop"] == 0
        assert gif.info["duration"] > 0
