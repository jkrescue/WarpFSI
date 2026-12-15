"""Single transverse degree of freedom with piecewise constant forcing."""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import warp as wp

from .device import resolve


@wp.kernel
def _advance(
    q: wp.array(dtype=wp.vec2d),
    actions: wp.array(dtype=wp.float64),
    index: int,
    m: wp.float64,
    c: wp.float64,
    k: wp.float64,
    h: wp.float64,
    out: wp.array(dtype=wp.vec2d),
):
    # Implicit midpoint: solve directly for the velocity at the half step.
    y, v = q[0][0], q[0][1]
    mid = (m * v + h * (actions[index] - k * y)) / (m + h * c + h * h * k)
    out[0] = wp.vec2d(y + wp.float64(2.0) * h * mid, wp.float64(2.0) * mid - v)


@wp.kernel
def _objective(
    q: wp.array(dtype=wp.vec2d), dt: wp.float64, cost: wp.array(dtype=wp.float64)
):
    wp.atomic_add(cost, 0, dt * q[0][0] * q[0][0])


@dataclass(frozen=True)
class Oscillator:
    mass: float = 1.0
    damping: float = 0.0
    stiffness: float = 1.0
    dt: float = 0.01

    def __post_init__(self):
        if (
            not np.isfinite([self.mass, self.damping, self.stiffness, self.dt]).all()
            or self.mass <= 0
            or self.dt <= 0
            or min(self.stiffness, self.damping) < 0
        ):
            raise ValueError(
                "Require positive mass and dt, nonnegative stiffness and damping"
            )

    def rollout(self, initial, forces, *, device="auto", gradient=False):
        """Return final (y,v), integral of y² and optional derivative wrt forces."""
        state = np.asarray(initial, dtype=np.float64)
        load = np.asarray(forces, dtype=np.float64)
        if (
            state.shape != (2,)
            or load.ndim != 1
            or not load.size
            or not np.isfinite(state).all()
            or not np.isfinite(load).all()
        ):
            raise ValueError("Expected finite (y,v) and nonempty 1-D forces")
        with wp.ScopedDevice(resolve(device)):
            q = wp.array(state.reshape(1, 2), dtype=wp.vec2d, requires_grad=gradient)
            a = wp.array(load, dtype=wp.float64, requires_grad=gradient)
            cost = wp.zeros(1, dtype=wp.float64, requires_grad=gradient)
            tape = wp.Tape() if gradient else nullcontext()
            with tape:
                for i in range(len(load)):
                    nxt = wp.empty_like(q, requires_grad=gradient)
                    wp.launch(
                        _advance,
                        1,
                        inputs=[
                            q,
                            a,
                            i,
                            self.mass,
                            self.damping,
                            self.stiffness,
                            self.dt / 2,
                        ],
                        outputs=[nxt],
                    )
                    wp.launch(_objective, 1, inputs=[nxt, self.dt], outputs=[cost])
                    q = nxt
            if gradient:
                tape.backward(loss=cost)
            return (
                q.numpy()[0].copy(),
                float(cost.numpy()[0]),
                a.grad.numpy().copy() if gradient else None,
            )
