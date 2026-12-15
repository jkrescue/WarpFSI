"""Periodic MAC projection and its discrete transpose."""

import numpy as np
import warp as wp


def divergence(u):
    return sum(np.roll(u[k], -1, axis=k) - u[k] for k in range(2))


class Projection:
    def __init__(self, n, xp):
        self.xp = xp
        self.lam = -4 * (
            xp.sin(xp.pi * xp.fft.fftfreq(n)[:, None]) ** 2
            + xp.sin(xp.pi * xp.fft.rfftfreq(n)[None, :]) ** 2
        )
        self.lam[0, 0] = 1

    def view(self, a):
        return a.numpy() if self.xp is np else self.xp.from_dlpack(a)

    def apply(self, u):
        fft = self.xp.fft
        phi = fft.irfft2(fft.rfft2(divergence(u)) / self.lam, s=u.shape[1:])
        return self.xp.stack(
            [u[k] - (phi - self.xp.roll(phi, 1, axis=k)) for k in range(2)]
        )

    def __call__(self, u, tape):
        out = wp.empty_like(u, requires_grad=tape is not None)
        self.view(out)[:] = self.apply(self.view(u))
        if tape is not None:
            # P = I - G (D G)^+ D.  G = -D^T on a uniform periodic grid.
            def backward():
                self.view(u.grad)[:] += self.apply(self.view(out.grad))

            tape.record_func(backward, [u, out])
        return out
