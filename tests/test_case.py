import json
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from warp_fsi import Case, Solver
from warp_fsi.cli import main


@pytest.mark.parametrize("interval", [None, 4])
def test_history_and_derivative(device, tmp_path, interval):
    case = replace(
        Case.preset("feedback"), steps=11, sample_every=3, checkpoint_interval=interval
    )
    case.save(tmp_path / "case.json")
    out = tmp_path / "run"
    report = Case.load(tmp_path / "case.json").run(out, device=device)
    assert json.loads((out / "summary.json").read_text()) == report
    series = np.genfromtxt(out / "history.csv", delimiter=",", names=True)
    np.testing.assert_equal(series["step"], [3, 6, 9, 11])
    model = Solver(device=device, **case.solver)
    state, cost, grad = model.rollout(np.full(11, 3.0), feedback=True, gradient=True)
    assert report["cost"] == pytest.approx(cost, abs=1e-12)
    assert report["wall_slip"] == pytest.approx(model.wall_slip(), abs=1e-12)
    np.testing.assert_allclose(np.load(out / "gradient.npy"), grad, atol=1e-12)
    assert series["y"][-1] == pytest.approx(state.y, abs=1e-12)
    assert series["reaction_x"][-1] == pytest.approx(
        model.diagnostics()["reaction_x"], abs=1e-12
    )
    with pytest.raises(FileExistsError):
        case.run(out, device=device)
    assert json.loads((out / "summary.json").read_text()) == report


def test_resume(device, tmp_path):
    case = Case(
        dict(mode="coupled", n=32, inlet=True),
        steps=7,
        actions=np.linspace(0.0, 0.15, 7).tolist(),
        sample_every=4,
    )
    a = case.run(tmp_path / "a", device=device)
    b = case.run(tmp_path / "b", device=device, restart=tmp_path / "a/state.npz")
    full = replace(case, steps=14, actions=case.actions * 2).run(
        tmp_path / "full", device=device
    )
    assert b["start_step"] == 7 and b["state"]["step"] == 14
    assert b["state"] == pytest.approx(full["state"], abs=1e-12)
    assert a["cost"] + b["cost"] == pytest.approx(full["cost"], abs=1e-12)
    with (
        np.load(tmp_path / "b/state.npz") as x,
        np.load(tmp_path / "full/state.npz") as y,
    ):
        np.testing.assert_allclose(x["u"], y["u"], atol=1e-12)
    assert not (tmp_path / "b/gradient.npy").exists()


@pytest.mark.parametrize(
    "mode", ["fluid", "oscillator", "prescribed", "fixed", "coupled"]
)
def test_modes(device, tmp_path, mode):
    case = Case(
        dict(n=32, mode=mode, inlet=mode != "oscillator"),
        steps=2,
        actions=0.01 if mode == "prescribed" else 0.0,
    )
    report = case.run(tmp_path / "out", device=device)
    assert report["state"]["step"] == 2
    if mode == "fixed":
        assert report["wake"]["cd"] > 0
    if mode == "prescribed":
        assert report["state"]["y"] == pytest.approx(0.01)


@pytest.mark.parametrize(
    "params",
    [
        dict(steps=0),
        dict(actions=True),
        dict(actions=[1]),
        dict(actions=float("nan")),
        dict(sample_every=-1),
        dict(checkpoint_interval=3),
        dict(solver={"device": "cpu"}),
    ],
)
def test_invalid_case(params):
    with pytest.raises(ValueError):
        Case(**(dict(solver={}, steps=2) | params))


def test_cli_errors(tmp_path, capsys):
    path = tmp_path / "bad.json"
    out = tmp_path / "out"
    for config in (
        '{"steps":3,"steps":7,"solver":{}}',
        '{"steps":3,"solver":{"typo":0}}',
        '{"steps":1,"solver":{},"feedback":true}',
    ):
        path.write_text(config)
        with pytest.raises(SystemExit) as error:
            main(["run", str(path), "--output", str(out)])
        assert error.value.code == 2
        assert "error:" in capsys.readouterr().err
        assert not out.exists() and not list(tmp_path.glob(".warp-fsi-*"))


def test_cli_subprocess(tmp_path, device):
    def invoke(*args):
        return subprocess.check_output(
            [sys.executable, "-m", "warp_fsi", *args], text=True
        )

    path = tmp_path / "feedback.json"
    invoke("init", "feedback", path)
    summary = json.loads(
        invoke("run", path, "--output", tmp_path / "out", "--device", device)
    )
    assert summary["cost"] == pytest.approx(1.91204473)
    assert summary["shared_derivative"] == pytest.approx(-0.005998090376)
    assert summary["device"] == device


@pytest.mark.parametrize("name,reference", [("cylinder", "wake"), ("free", "free")])
def test_reference_trajectory(name, reference, device, tmp_path, request):
    from pathlib import Path

    if not request.config.getoption("--long-cases"):
        pytest.skip("Use --long-cases to run full reference trajectories")
    out = tmp_path / name
    case = Case.preset(name)
    result = case.run(out, device=device)
    assert result["state"]["step"] == case.steps
    assert result["diagnostics"]["max_div"] < 1.0e-10
    history = np.genfromtxt(out / "history.csv", names=True, delimiter=",")
    diameter = case.solver["diameter"]
    fields = {"t": history["time"] * 0.1 / diameter}
    if name == "cylinder":
        fields.update(
            cd=history["reaction_x"] / (0.005 * diameter),
            cl=history["reaction_y"] / (0.005 * diameter),
        )
    else:
        fields.update(
            y=history["y"] / diameter,
            v=history["velocity"] / 0.1,
            reaction=history["reaction_y"],
        )
    root = Path(__file__).resolve().parents[1]
    with np.load(root / "results/validation/traces.npz") as data:
        expected = data[reference]
        for key, values in fields.items():
            np.testing.assert_allclose(values, expected[key], rtol=1.0e-6, atol=1.0e-8)
        if name == "cylinder":
            assert result["wake"]["recirculation"] == pytest.approx(
                expected["recirculation"][-1], rel=1.0e-6
            )
