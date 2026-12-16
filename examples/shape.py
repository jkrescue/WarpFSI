"""Fixed-area shape optimization for a translating, spring-mounted ellipse."""

import argparse
import json
from contextlib import nullcontext

import numpy as np
import warp as wp

from warp_fsi import checkpointed, coupled_step, flow, ibm, structure


@wp.kernel
def integrate(
    q: structure.Body, old: structure.Vector, dt: wp.float64, out: structure.Vector
):
    out[0] = old[0] + dt * (q[0][0] * q[0][0] + q[1][0] * q[1][0])


def evaluate(
    plan,
    initial,
    material,
    viscosity,
    speed,
    axes,
    dt,
    count,
    steps,
    *,
    gradient=False,
    interval=None,
):
    """Fixed initial flow. Include running loss in the state to span tape boundaries."""
    with wp.ScopedDevice(plan.device):

        def variable(values):
            return wp.array(values, dtype=wp.float64, requires_grad=gradient)

        p = variable(material)
        nu = variable([viscosity])
        inlet = variable([speed])
        radii = variable(axes)
        markers = wp.empty((count, 2), dtype=wp.float64, requires_grad=gradient)
        weights = wp.empty(count, dtype=wp.float64, requires_grad=gradient)
        forces = wp.zeros((steps, 2), dtype=wp.float64)
        start = (*initial, wp.zeros(1, dtype=wp.float64))
        tape = wp.Tape() if gradient else None

        def advance(i, state, local):
            u, q, cost = state
            u, q = coupled_step(
                plan,
                u,
                q,
                markers,
                forces,
                i,
                p,
                nu,
                gain,
                dt,
                tape=local,
                inlet_speed=inlet,
            )
            total = wp.empty_like(cost, requires_grad=local is not None)
            wp.launch(integrate, 1, inputs=[q, cost, dt], outputs=[total])
            return u, q, total

        with tape or nullcontext():
            center = wp.vec2d(plan.n / 2, plan.n / 2)
            wp.launch(
                ibm.ellipse_markers,
                count,
                inputs=[center, radii],
                outputs=[markers, weights],
            )
            gain = structure.translation_gains(p, dt, weights)
            if not gradient or interval is None:
                state = start
                for i in range(steps):
                    state = advance(i, state, tape)
        if gradient and interval is not None:
            state = checkpointed(
                advance,
                start,
                steps,
                interval=interval,
                tape=tape,
                parameters=[p, nu, inlet, markers, gain],
            )
        loss = state[-1]
        value = float(loss.numpy()[0])
        if not np.isfinite(value):
            raise FloatingPointError("Invalid trajectory")
        if not gradient:
            return value
        tape.backward(loss=loss)
        g = np.concatenate([x.grad.numpy() for x in (radii, p, nu, inlet)])
        if not np.isfinite(g).all():
            raise FloatingPointError("Non-finite sensitivity")
        return value, g


def optimize(device="cuda:0", backend="warp", steps=64, iterations=4):
    n, radius = 48, 4.0
    plan = flow.Projector(n, inlet=True, device=device, backend=backend)
    field = np.zeros((2, n, n))
    field[0] = 0.1
    initial = (
        wp.array(field, dtype=wp.float64, device=device),
        wp.array([[0.0, 0.0], [0.3, 0.0]], dtype=wp.vec2d, device=device),
    )

    def objective(z, grad=False):
        axes = radius * np.exp([z, -z])
        result = evaluate(
            plan,
            initial,
            [np.pi * radius**2, 0.2, 0.3],
            0.02,
            0.1,
            axes,
            0.5,
            32,
            steps,
            gradient=grad,
            interval=8,
        )
        if grad:
            value, g = result
            return value, g[0] * axes[0] - g[1] * axes[1]
        return result

    history = []
    z = 0.0
    for _ in range(iterations):
        value, d = objective(z, True)
        history.append([float(z), value])
        if abs(d) < 1.0e-12:
            break
        for h in 0.06 * 0.5 ** np.arange(10):
            trial = np.clip(z - h * np.sign(d), -0.18, 0.18)
            if trial == z:
                break
            if objective(trial) < value:
                z = trial
                break
        else:
            break
        if history[-1][0] == z:
            break
    if not history or z != history[-1][0]:
        history.append([float(z), objective(z)])
    return dict(steps=steps, axes=(radius * np.exp([z, -z])).tolist(), history=history)


def wake_study(device):
    """Fixed developed wake. Check an area-preserving shape direction and inlet speed."""
    from warp_fsi import Case, Solver

    s = Solver(**Case.preset("planar").solver, device=device)
    s.rollout(np.zeros((10800, 2)))
    initial = (s.u, s.q)

    def run(z=0.0, speed=0.1, gradient=False, log_k=0.0):
        return evaluate(
            s.project,
            initial,
            [s.mass, s.c, s.k * np.exp(log_k)],
            s.nu,
            speed,
            6 * np.exp([z, -z]),
            s.dt,
            s.count,
            900,
            gradient=gradient,
            interval=16,
        )

    value, g = run(gradient=True)
    reference = s.rollout(np.zeros((900, 2)))[1]
    np.testing.assert_allclose(value, reference, rtol=1.0e-9)
    results = dict(
        steps=900, interval=16, loss=value, reference=reference, gradient=g.tolist()
    )
    for key, h, ad in (("z", 1.0e-5, 6 * (g[0] - g[1])), ("speed", 1.0e-6, g[6])):
        start = 0.0 if key == "z" else 0.1
        fd = (run(**{key: start + h}) - run(**{key: start - h})) / (2 * h)
        np.testing.assert_allclose(ad, fd, rtol=2.0e-4)
        results[key] = dict(ad=float(ad), central=fd, delta=h)
    # Keep area and inlet speed fixed. Bound the combined log design change.
    direction = np.array([6 * (g[0] - g[1]), s.k * g[4]])
    dz, dk = -0.06 * direction / np.linalg.norm(direction)
    updated = run(z=dz, log_k=dk)
    results["trial"] = dict(z=float(dz), log_k=float(dk), loss=updated)
    return results


def trajectory_metrics(device, diameter, z, log_k):
    """Run a design from uniform flow over 144 convective units."""
    from examples.validate import refined_case
    from warp_fsi import Solver

    case = refined_case(diameter, 0.8)
    s = Solver(**case.solver, device=device)
    with wp.ScopedDevice(s.device):
        material = wp.array([s.mass, s.c, s.k * np.exp(log_k)], dtype=wp.float64)
        axes = wp.array((diameter / 2) * np.exp([z, -z]), dtype=wp.float64)
        weights = wp.empty(s.count, dtype=wp.float64)
        markers = wp.empty_like(s.markers)
        wp.launch(
            ibm.ellipse_markers,
            s.count,
            inputs=[wp.vec2d(s.n / 2, s.n / 2), axes],
            outputs=[markers, weights],
        )
        gain = structure.translation_gains(material, s.dt, weights)
        nu = wp.array([s.nu], dtype=wp.float64)
        forces = wp.zeros((1, 2), dtype=wp.float64)
        u, q = s.u, s.q
        positions = []
        for i in range(case.steps):
            u, q = coupled_step(
                s.project, u, q, markers, forces, 0, material, nu, gain, s.dt
            )
            if i >= case.steps // 2 and (i + 1) % case.sample_every == 0:
                positions.append(q.numpy()[:, 0].copy() / diameter)
        x, y = np.array(positions).T
        return dict(
            mean_square=float(np.mean(x * x + y * y)),
            rms_y=float(np.sqrt(np.mean(y * y))),
            mean_x=float(np.mean(x)),
        )


def independent(device, diameter=12):
    """Fit on D=12, then evaluate both designs at the requested resolution."""
    study = wake_study(device)
    trial = study["trial"]
    return dict(
        wake=study,
        diameter=diameter,
        base=trajectory_metrics(device, diameter, 0.0, 0.0),
        candidate=trajectory_metrics(device, diameter, trial["z"], trial["log_k"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backend", choices=("warp", "fft"), default="warp")
    mode.add_argument(
        "--wake", action="store_true", help="900-step derivative check using FFT"
    )
    mode.add_argument(
        "--independent",
        action="store_true",
        help="Also restart each design from uniform flow using FFT",
    )
    parser.add_argument(
        "--diameter",
        type=int,
        choices=(8, 12, 16),
        help="Validation grid for --independent",
    )
    args = parser.parse_args()
    if args.diameter and not args.independent:
        parser.error("--diameter requires --independent")
    if args.independent:
        result = independent(args.device, args.diameter or 12)
    elif args.wake:
        result = wake_study(args.device)
    else:
        result = optimize(args.device, args.backend)
    print(json.dumps(result, indent=2, allow_nan=False))
