import json
from pathlib import Path

import numpy as np
import pytest

from warp_fsi import Solver
from warp_fsi.benchmark import run
from warp_fsi.device import resolve

REFERENCE = json.loads((Path(__file__).parents[1] / "results/smoke.json").read_text())


@pytest.mark.parametrize("ref", REFERENCE["rows"])
def test_periodic_cylinder(device, ref):
    row = run(ref["n"], ref["steps"], ref["iters"], device)
    assert row["device"] == device
    assert row["max_div"] < 1.0e-5
    for key in ["initial_slip", "final_slip", "mean_u"]:
        assert row[key] == pytest.approx(ref[key], abs=2.0e-5)


def test_free_vibration(device):
    model = Solver(mode="oscillator", dt=0.01, device=device, initial=(1.0, 0.0))
    state, _, _ = model.rollout(np.zeros(100))
    q = np.array([state.y, state.velocity])
    np.testing.assert_allclose(q, [np.cos(1.0), -np.sin(1.0)], atol=1.0e-5)
    assert q @ q == pytest.approx(1.0, abs=1.0e-12)


@pytest.mark.parametrize("steps", [1, 8, 32])
def test_directional_derivative(device, steps):
    model = Solver(
        mode="oscillator",
        device=device,
        initial=(0.4, -0.3),
        mass=2.0,
        damping=0.1,
        stiffness=3.0,
        dt=0.05,
    )
    rng = np.random.default_rng(7)
    a, d = rng.normal(size=(2, steps))

    def evaluate(f, grad=False):
        model.reset()
        return model.rollout(f, gradient=grad)

    _, _, g = evaluate(a, True)
    eps = 1.0e-5
    fd = (evaluate(a + eps * d)[1] - evaluate(a - eps * d)[1]) / (2 * eps)
    assert abs(fd) > 1.0e-10
    assert g @ d == pytest.approx(fd, rel=1.0e-5, abs=1.0e-11)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        resolve("cuda:999999")
    with pytest.raises(ValueError):
        run(n=0)
    with pytest.raises(ValueError):
        Solver(mode="oscillator", mass=0, device="cpu")


def test_report_is_portable_and_never_overwrites(device, tmp_path, monkeypatch):
    import sys

    from warp_fsi.benchmark import main

    target = tmp_path / "reports" / "case.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "warp-fsi",
            "--device",
            device,
            "--output",
            str(target),
            "--repeat",
            "2",
            "--steps",
            "1",
        ],
    )
    main()
    report = json.loads(target.read_text())
    assert report["device"] == device
    assert report["backend"] == ("numpy" if device == "cpu" else "cupy")
    assert len(report["seconds"]) == 2
    with pytest.raises(FileExistsError):
        main()
    assert json.loads(target.read_text()) == report


def test_json_stdout(device):
    import subprocess
    import sys

    report = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from warp_fsi.benchmark import main; main()",
            "--device",
            device,
            "--steps",
            "1",
            "--repeat",
            "1",
        ],
        text=True,
    )
    assert json.loads(report)["device"] == device
