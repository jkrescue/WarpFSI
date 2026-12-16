"""Pressure impulse on a unit square MAC lattice."""

from contextlib import contextmanager

import numpy as np
import warp as wp


def divergence(u):
    return sum(np.roll(u[k], -1, axis=k) - u[k] for k in range(2))


class Projector:
    """Reusable pressure plan for periodic or prescribed inlet / zero pressure exit flow.

    Pass distinct contiguous float64 arrays and, when differentiating, the
    recording wp.Tape. Keep all launches and backward on the same stream.
    """

    def __init__(self, n, *, device=None, inlet=False, backend="fft"):
        if type(n) is not int or n < 2 or type(inlet) is not bool:
            raise ValueError("Expected integer n >= 2 and boolean inlet")
        self.device = wp.get_device(device)
        self.n = n
        self.inlet = inlet
        self.outlet = None
        self._spectral = None
        if backend == "warp":
            from ._spectral import Spectral

            self.xp = np
            self._spectral = Spectral(n, inlet, self.device)
            return
        if backend != "fft":
            raise ValueError("Expected fft or warp pressure backend")
        xp = np
        if self.device.is_cuda:
            try:
                import cupy as xp
            except ImportError as exc:
                raise ImportError(
                    "CUDA projection requires the cu12 or cu13 extra"
                ) from exc
        self.xp = xp
        with self.scope():
            nx = 4 * n if inlet else n
            lam = -4 * (
                xp.sin(xp.pi * xp.fft.fftfreq(nx)[:, None]) ** 2
                + xp.sin(xp.pi * xp.fft.rfftfreq(n)[None, :]) ** 2
            )
            lam[0, 0] = 1.0
            self.inverse = 1.0 / lam
            self.inverse[0, 0] = 0.0

    @contextmanager
    def scope(self):
        with wp.ScopedDevice(self.device):
            if self.xp is np:
                yield
            else:
                with (
                    self.xp.cuda.Device(self.device.ordinal),
                    self.xp.cuda.ExternalStream(wp.get_stream().cuda_stream),
                ):
                    yield

    def view(self, a):
        return a.numpy() if self.xp is np else self.xp.from_dlpack(a)

    def solve(self, rhs):
        """Low-level FFT backend hook for NumPy or CuPy arrays."""
        if self._spectral is not None:
            raise TypeError(
                "Use poisson(rhs, phi) with Warp arrays for the warp backend"
            )
        xp = self.xp
        if self.inlet:
            # Odd about the outlet face, even about the inlet face.
            odd = xp.concatenate((rhs, -rhs[::-1]))
            rhs = xp.concatenate((odd, odd[::-1]))
        return xp.fft.irfft2(xp.fft.rfft2(rhs) * self.inverse, s=rhs.shape)[: self.n]

    def _check(self, tape, rhs, phi, *fields):
        if tape is not None and not isinstance(tape, wp.Tape):
            raise TypeError("Expected wp.Tape")
        regions = []
        for i, a in enumerate((rhs, phi, *fields)):
            shape = (self.n, self.n) if i < 2 else (2, self.n, self.n)
            if (
                not isinstance(a, wp.array)
                or a.device != self.device
                or a.shape != shape
                or a.dtype != wp.float64
                or not a.is_contiguous
            ):
                raise ValueError(
                    f"Expected contiguous float64 {shape} on {self.device}"
                )
            if a.requires_grad != (tape is not None):
                raise ValueError(
                    "Pass the recording tape and enable gradients on every buffer, or disable both"
                )
            for buf in (a, a.grad) if tape is not None else (a,):
                lo, hi = buf.ptr, buf.ptr + buf.size * 8
                if any(lo < end and start < hi for start, end in regions):
                    raise ValueError("Projection buffers must not overlap")
                regions.append((lo, hi))

    def _inverse(self, rhs, phi, *, add=False):
        if self._spectral is not None:
            self._spectral.apply(rhs, phi, add)
        elif add:
            self.view(phi)[:] += self.solve(self.view(rhs))
        else:
            self.view(phi)[:] = self.solve(self.view(rhs))

    def _poisson(self, rhs, phi, tape):
        self._inverse(rhs, phi)
        if tape is not None:
            # Only the scalar inverse Laplacian is symmetric. Warp handles
            # the two different boundary stencils in divergence and correct.
            def backward():
                with self.scope():
                    self._inverse(phi.grad, rhs.grad, add=True)

            tape.record_func(backward, [rhs, phi])

    def poisson(self, rhs, phi, *, tape=None):
        """Solve L phi = rhs on (n,n). Periodic mode removes the mean."""
        self._check(tape, rhs, phi)
        with self.scope():
            self._poisson(rhs, phi, tape)

    def _launch(self, u, out, rhs, phi, tape, *, scratch=False):
        from . import flow

        wp.launch(
            flow.divergence,
            rhs.shape,
            inputs=[u, int(self.inlet)],
            outputs=[rhs],
            record_tape=not scratch,
        )
        self._poisson(rhs, phi, None if scratch else tape)
        wp.launch(
            flow.correct,
            u.shape,
            inputs=[u, phi, int(self.inlet)],
            outputs=[out],
            record_tape=not scratch,
        )

        if scratch and tape is not None:
            # The reference step exposes only out. Both stencils are linear
            # with fixed coefficients, so their VJPs never need old rhs/phi.
            # Reuse the same buffers for every projection on this stream.
            def backward():
                phi.grad.zero_()
                wp.launch(
                    flow.correct,
                    u.shape,
                    inputs=[u, phi, int(self.inlet)],
                    outputs=[out],
                    adj_inputs=[u.grad, phi.grad, None],
                    adj_outputs=[out.grad],
                    adjoint=True,
                )
                self._inverse(phi.grad, rhs.grad)
                wp.launch(
                    flow.divergence,
                    rhs.shape,
                    inputs=[u, int(self.inlet)],
                    outputs=[rhs],
                    adj_inputs=[u.grad, None],
                    adj_outputs=[rhs.grad],
                    adjoint=True,
                )

            tape.record_func(backward, [u, out])

    def __call__(self, u, out, *, rhs, phi, tape=None):
        """Project (2,n,n) u into out. Retain divergence and pressure impulse."""
        self._check(tape, rhs, phi, u, out)
        with self.scope():
            self._launch(u, out, rhs, phi, tape)
