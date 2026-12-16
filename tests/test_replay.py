import numpy as np
import pytest
import warp as wp

from examples.shape import evaluate, optimize
from warp_fsi import checkpointed, flow, ibm, structure


def test_ellipse_sensitivities(device):
    plan = flow.Projector(32, device=device, inlet=True, backend="warp")
    field = np.zeros((2, 32, 32))
    field[0] = 0.1
    initial = (
        wp.array(field, dtype=wp.float64, device=device),
        wp.array([[0.06, 0.01], [0.2, -0.01]], dtype=wp.vec2d, device=device),
    )
    x = np.array([4.2, 3.8, 48.0, 0.3, 0.5, 0.02, 0.1])

    def run(x, **kw):
        return evaluate(plan, initial, x[2:5], x[5], x[6], x[:2], 0.5, 32, 11, **kw)

    value, g = run(x, gradient=True)
    for interval in (1, 4, 16):
        c, grad = run(x, gradient=True, interval=interval)
        assert c == pytest.approx(value, rel=1e-12)
        np.testing.assert_allclose(grad, g, rtol=1e-10, atol=1e-12)
    for i, d in enumerate(np.diag(1.0e-5 * x)):
        fd = (run(x + d) - run(x - d)) / (2 * d[i])
        assert abs(fd) > 1.0e-5
        assert g[i] == pytest.approx(fd, rel=1.0e-6, abs=1.0e-9)


def test_circle_equivalence(device):
    with wp.ScopedDevice(device):
        p = wp.array([36.0, 0.2, 0.1], dtype=wp.float64)
        radii = wp.array([4.0, 4.0], dtype=wp.float64)
        points = wp.empty((30, 2), dtype=wp.float64)
        weights = wp.empty(30, dtype=wp.float64)
        gain = wp.empty(1, dtype=wp.float64)
        wp.launch(
            ibm.ellipse_markers,
            30,
            inputs=[wp.vec2d(0.0, 0.0), radii],
            outputs=[points, weights],
        )
        wp.launch(structure.coupling_gain, 1, inputs=[p, 0.5, 4.0, 30], outputs=[gain])
        np.testing.assert_allclose(
            np.linalg.norm(points.numpy(), axis=1), 4.0, rtol=1.0e-12
        )
        assert weights.numpy().sum() == pytest.approx(8 * np.pi, rel=1e-12)
        np.testing.assert_allclose(
            structure.translation_gains(p, 0.5, weights).numpy(),
            gain.numpy()[0],
            rtol=1.0e-12,
        )


def test_checkpointed_structure(device):
    # External initial state, distributed forces, shared material and terminal loss.
    with wp.ScopedDevice(device):
        initial = wp.array([[0.2, -0.02]], dtype=wp.vec2d, requires_grad=True)
        p = wp.array([4.0, 0.25, 0.4], dtype=wp.float64, requires_grad=True)
        f = wp.array(
            np.sin(np.arange(71))[:, None].copy(), dtype=wp.float64, requires_grad=True
        )

        def step(i, state, tape):
            out = wp.empty_like(state[0], requires_grad=tape is not None)
            wp.launch(
                structure.advance_material,
                1,
                inputs=[state[0], f, i, p, 0.25],
                outputs=[out],
            )
            return (out,)

        for interval in (None, 8):
            tape = wp.Tape()
            state = (initial,)
            if interval is None:
                with tape:
                    for i in range(71):
                        state = step(i, state, tape)
            else:
                state = checkpointed(
                    step, state, 71, interval=interval, tape=tape, parameters=[p, f]
                )
            loss = wp.zeros(1, dtype=wp.float64, requires_grad=True)
            with tape:
                wp.launch(
                    structure.displacement_cost,
                    1,
                    inputs=[state[0], 0.25],
                    outputs=[loss],
                )
            for _ in range(2):
                tape.backward(loss=loss)
                actual = np.concatenate(
                    [a.grad.numpy().ravel() for a in (initial, p, f)]
                )
                if interval is None:
                    reference = actual
                np.testing.assert_allclose(actual, reference, atol=1.0e-12)
                tape.zero()
                for a in (initial, p, f):
                    assert not a.grad.numpy().any()


def test_replay_contract(device):
    tape = wp.Tape()
    a = wp.zeros(1, dtype=wp.float64, device=device)
    with pytest.raises(ValueError):
        checkpointed(None, (a,), 2, interval=0, tape=tape)
    with pytest.raises(ValueError):
        checkpointed(lambda i, state, t: state, (a,), 2, interval=1, tape=tape)
    with tape, pytest.raises(RuntimeError):
        checkpointed(None, (a,), 2, interval=1, tape=tape)


def test_fixed_area(device):
    result = optimize(device, steps=16, iterations=2)
    assert np.prod(result["axes"]) == pytest.approx(16.0)
    assert result["history"][-1][1] < result["history"][0][1]


@pytest.mark.parametrize("case", ["fluid", "solid"])
def test_continuum_data(device, case):
    from examples.design import analytic_inverse

    result = analytic_inverse(case, device, interval=7)
    # Even a converged inverse has a predictable discretization bias.
    assert result["estimate"][0] == pytest.approx(result["discrete"], rel=1e-6)
    assert result["loss"][-1] < 1e-12
    assert abs(result["estimate"][0] - result["truth"]) > 1e-5


def test_joint_inlet_fit(device):
    from examples.design import identify

    result = identify(device, iterations=24, interval=7, fit_inlet=True)
    np.testing.assert_allclose(result["estimate"], result["truth"], rtol=1e-5)
    assert np.all(np.diff(result["loss"]) < 0)


def test_wake_derivatives(device, request):
    if not request.config.getoption("--long-cases"):
        pytest.skip("Use --long-cases for developed-wake gradients")
    from examples.shape import wake_study

    result = wake_study(device)
    assert result["trial"]["loss"] < result["loss"]
    assert result["loss"] == pytest.approx(45998.8544, rel=1.0e-5)
