"""MAC projections for periodic and inlet/outlet domains."""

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

    transpose = apply

    def __call__(self, u, tape):
        out = wp.empty_like(u, requires_grad=tape is not None)
        self.view(out)[:] = self.apply(self.view(u))
        if tape is not None:
            # The outlet closure requires its own transpose.
            def backward():
                self.view(u.grad)[:] += self.transpose(self.view(out.grad))

            tape.record_func(backward, [u, out])
        return out


class OutletProjection(Projection):
    """MAC inlet with prescribed normal velocity, p=0 on the outlet face.
    The last normal face is implicit. L uses even/odd cell-centred extensions.
    """

    def __init__(self, n, xp):
        self.xp = xp
        self.outlet = None
        self.n = n
        self.lam = -4 * (
            xp.sin(xp.pi * xp.fft.fftfreq(4 * n)[:, None]) ** 2
            + xp.sin(xp.pi * xp.fft.rfftfreq(n)[None, :]) ** 2
        )
        self.lam[0, 0] = 1

    def solve(self, rhs):
        xp = self.xp
        odd = xp.concatenate((rhs, -rhs[::-1]))
        extended = xp.concatenate((odd, odd[::-1]))
        return xp.fft.irfft2(xp.fft.rfft2(extended) / self.lam, s=extended.shape)[
            : self.n
        ]

    def apply(self, u):
        xp = self.xp
        rhs = xp.roll(u[1], -1, axis=1) - u[1]
        rhs[:-1] += u[0, 1:] - u[0, :-1]
        phi = self.solve(rhs)
        out = u.copy()
        out[0, 1:] -= phi[1:] - phi[:-1]
        out[1] -= phi - xp.roll(phi, 1, axis=1)
        self.outlet = u[0, -1] + 2 * phi[-1]
        return out

    def transpose(self, u):
        # D omits the last normal difference; G leaves the inlet unchanged.
        xp = self.xp
        rhs = u[1] - xp.roll(u[1], -1, axis=1)
        rhs[1:] += u[0, 1:]
        rhs[:-1] -= u[0, 1:]
        phi = self.solve(rhs)
        out = u.copy()
        out[0, :-1] += phi[:-1]
        out[0, 1:] -= phi[:-1]
        out[1] += phi - xp.roll(phi, 1, axis=1)
        return out
