"""Check measurement definitions independently of long CFD trajectories."""

import numpy as np
import pytest

from examples import motion, validate, wake


def test_shedding_measurement():
    rows = [
        dict(t=t, cl=np.sin(2 * np.pi * 0.15 * t), cd=1.5, slip=0.01, div=0.0)
        for t in np.arange(1, 801) / 5
    ]
    data = validate.fixed(rows, 100, 288, 12)
    assert data["st"]["value"] == pytest.approx(0.15, abs=1e-6)
    assert data["st"]["error_pct"] == pytest.approx(100 * (0.15 / 0.164 - 1), abs=0.001)
    with pytest.raises(ValueError, match="complete"):
        validate.fixed(rows[1:], 100, 288, 12)


def test_distinct_frequencies():
    rows = [
        dict(
            t=t,
            y=0.4 * np.sin(2 * np.pi * t / 6),
            wake_v=np.cos(2 * np.pi * t / 4),
            slip=0.002,
            div=0.0,
        )
        for t in np.arange(1, 1201) * 0.12
    ]
    data = validate.response(rows, 6)
    assert data["amplitude"] == pytest.approx(0.4)
    assert data["f_over_fn"] == pytest.approx(1.0)
    assert data["wake_over_body"] == pytest.approx(1.5, abs=1e-5)
    assert data["rms_ratio"] == pytest.approx(1.0)
    del rows[901]
    with pytest.raises(ValueError, match="Incomplete"):
        validate.response(rows, 6)


def test_probes(device):
    row = next(
        motion.trace("free", device, n=48, d=6, probe=True, interpolation="cubic")
    )
    assert np.isfinite(row["wake_v"])
    assert row["div"] < 1e-12
    with pytest.raises(ValueError, match="probe"):
        next(motion.trace("free", device, n=32, d=8, probe=True))
    row = next(
        wake.trace(
            device=device, n=48, diameter=6, re=100, samples=5, interpolation="cubic"
        )
    )
    assert row["t"] == pytest.approx(0.2)
    assert row["div"] < 1e-12


@pytest.mark.parametrize("planar", [False, True])
def test_policy_restart(device, planar):
    pytest.importorskip("hydrogym")
    result = validate.control(device, blocks=2, planar=planar)
    assert result["free"]["net_work"] == 0
    assert result["feedback"]["net_work"] < 0
    assert result["feedback"]["max_div"] < 1e-12


def test_disk_and_harmonic():
    from examples.loads import disk_rule, harmonic

    points, weights = disk_rule(8, 12)
    assert weights.sum() == pytest.approx(16 * np.pi)
    np.testing.assert_allclose(weights @ points, 0.0, atol=1e-12)
    np.testing.assert_allclose(weights @ (points**2), 64 * np.pi, atol=1e-12)
    theta = np.arange(100) * 2 * np.pi / 50
    y = 1.4 * np.sin(theta - np.pi / 3) + 0.7 * np.sin(2 * theta) + 0.2
    assert harmonic(theta, y) == pytest.approx(dict(amplitude=1.4, phase_deg=-60.0))


def test_transverse_balance(device):
    from examples.loads import oscillating

    result = oscillating(device, "conservative", 0.75, d=8, cycles=2)
    assert result["samples"] == 50
    assert max(result["balance_error_cl"]) < 1e-10
    assert result["quadrature_error_cl"] < 5e-4
    assert result["raw"]["amplitude"] > result["integrated"]["amplitude"] > 0.1


@pytest.mark.parametrize("scheme,h", [("advective", 1.5), ("conservative", 0.75)])
def test_wake_gain(device, scheme, h):
    result = validate.gain_gradient(device, scheme, h, warmup=32, steps=40)
    assert abs(result["adjoint"]) > 1e-6
    np.testing.assert_allclose(
        result["central"], result["adjoint"], rtol=2e-6, atol=1e-9
    )
