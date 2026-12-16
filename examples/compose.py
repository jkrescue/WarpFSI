"""A differentiable cylinder trajectory assembled entirely with public operators."""

import numpy as np
import warp as wp

from warp_fsi import flow, ibm, structure


def trajectory(actions, *, device="cpu", inlet=True, backend="warp"):
    n, diameter, dt = 32, 8, 0.5
    mass = np.pi * (diameter / 2) ** 2
    count = round(np.pi * diameter / 1.5)
    theta = np.arange(count) * 2 * np.pi / count
    points = n / 2 + diameter / 2 * np.column_stack((np.cos(theta), np.sin(theta)))
    gain = np.pi * diameter / count / (1 + np.pi * diameter / (mass + (dt / 2) ** 2))
    initial = np.zeros((2, n, n))
    initial[0] = 0.1
    with wp.ScopedDevice(device):
        plan = flow.Projector(n, inlet=inlet, backend=backend)
        markers = wp.array(points, dtype=wp.float64)
        force = wp.array(actions, dtype=wp.float64, requires_grad=True)
        u = wp.array(initial, dtype=wp.float64, requires_grad=True)
        q = wp.array([[0.13, 0.01]], dtype=wp.vec2d, requires_grad=True)
        cost = wp.zeros(1, dtype=wp.float64, requires_grad=True)

        def project(field, tape):
            out = wp.empty_like(field)
            rhs = wp.empty((n, n), dtype=wp.float64, requires_grad=True)
            plan(field, out, rhs=rhs, phi=wp.empty_like(rhs), tape=tape)
            return out

        with wp.Tape() as tape:
            for i in range(len(actions)):
                body = wp.empty_like(q)
                pred = wp.empty_like(u)
                wp.launch(
                    structure.advance,
                    1,
                    inputs=[q, force, i, mass, 0.0, 1.0, dt],
                    outputs=[body],
                )
                wp.launch(
                    flow.predict,
                    u.shape,
                    inputs=[u, 0.02, dt, int(inlet), 0],
                    outputs=[pred],
                )
                fluid = project(pred, tape)

                # One correction per step for this short integration test.
                delta = wp.zeros_like(u)
                impulse = wp.zeros(2, dtype=wp.float64, requires_grad=True)
                slip = wp.empty((count, 2), dtype=wp.float64)
                wp.launch(
                    ibm.transverse_correction,
                    slip.shape,
                    inputs=[fluid, markers, q, body, dt, gain],
                    outputs=[delta, impulse, slip],
                )
                corrected = wp.empty_like(u)
                wp.launch(flow.add, u.shape, inputs=[fluid, delta], outputs=[corrected])
                u = project(corrected, tape)
                q = wp.empty_like(body)
                wp.launch(
                    structure.react,
                    1,
                    inputs=[body, impulse, mass, 0.0, 1.0, dt],
                    outputs=[q],
                )
                wp.launch(
                    structure.displacement_cost, 1, inputs=[q, dt], outputs=[cost]
                )

        tape.backward(loss=cost)
        return q.numpy()[0], u.numpy(), cost.numpy()[0], force.grad.numpy()


if __name__ == "__main__":
    state, _, cost, gradient = trajectory([0.1, -0.2, 0.05])
    print(state, cost, gradient)
