# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pressure impulse on a unit square MAC lattice."""

from contextlib import contextmanager
from typing import Literal

import numpy as np

import warp as wp
from warp._src.context import DeviceLike
from warp._src.ibm import flow


@contextmanager
def _array_scope(device, xp):
    """Keep FFT operations on the caller's Warp device and stream."""
    with wp.ScopedDevice(device):
        if xp is np:
            yield
            return
        with xp.cuda.Device(device.ordinal):
            stream = wp.get_stream()
            wrap = getattr(xp.cuda.Stream, "from_external", None)
            with wrap(stream) if wrap is not None else xp.cuda.ExternalStream(stream.cuda_stream):
                yield


@wp.kernel
def _extend_inlet(src: wp.array2d[wp.float64], dst: wp.array2d[wp.float64]):
    # Even reflection at the inlet and odd reflection at the outlet.
    i, j = wp.tid()
    n = src.shape[0]
    a = src[i, j]
    dst[i, j] = a
    dst[2 * n - 1 - i, j] = -a
    dst[2 * n + i, j] = -a
    dst[4 * n - 1 - i, j] = a


class _FFTWorkspace:
    """Single-stream scratch for the Poisson inverse and its transpose."""

    def __init__(self, plan):
        from cupy.cuda import cufft  # noqa: PLC0415
        from cupyx.scipy.fft import get_fft_plan  # noqa: PLC0415

        self.xp = plan.xp
        self.stream = wp.get_stream()
        self.cufft = cufft
        self.inlet = plan.inlet
        shape = (plan.inverse.shape[0], plan.n)
        self.buffer = wp.empty(shape, dtype=wp.float64)
        self.real = plan.view(self.buffer)
        self.spectrum = plan.xp.empty(plan.inverse.shape, dtype=plan.xp.complex128)
        self.scale = plan.inverse / self.buffer.size
        self.forward = get_fft_plan(self.real, axes=(0, 1), value_type="R2C")
        self.backward = get_fft_plan(self.spectrum, shape=shape, axes=(0, 1), value_type="C2R")

    def apply(self, rhs, dst, add):
        # Only the enclosing Poisson operator is recorded on the tape.
        if self.inlet:
            wp.launch(_extend_inlet, rhs.shape, inputs=[rhs], outputs=[self.buffer], record_tape=False)
            src = self.real
        else:
            src = self.xp.from_dlpack(rhs)

        self.forward.fft(src, self.spectrum, self.cufft.CUFFT_FORWARD)
        self.spectrum *= self.scale
        # A periodic forward solve can write directly to the caller's array.
        # Backward must preserve contributions from other paths on the tape.
        out = self.real if self.inlet or add else dst
        self.backward.fft(self.spectrum, out, self.cufft.CUFFT_INVERSE)
        if add:
            dst[:] += out[: rhs.shape[0]]
        elif self.inlet:
            dst[:] = out[: rhs.shape[0]]


class PressureProjector:
    """Reusable pressure plan for periodic or prescribed inlet / zero pressure exit flow.

    Pass distinct contiguous FP64 arrays and, when differentiating, the
    recording :class:`warp.Tape`. Keep all launches and backward on the same stream.
    On CUDA the FFT plan reuses scratch on its creation stream. Use a
    separate projector per concurrent stream, including during graph replay.

    The inlet mode reconstructs the outlet normal predictor on each call.
    For iterative IBM forcing, project the predictor once, then project each
    grid impulse separately and add its projected increment to the velocity.

    Args:
        n: Number of cells per side of the square grid.
        device: Warp device owning the input, output and scratch arrays.
        inlet: Prescribe inlet velocity and zero outlet pressure in x. Otherwise x is periodic.
            Both modes are periodic in y.
        backend: ``"warp"`` uses separable transforms for small grids without extra dependencies.
            For larger grids use ``"fft"``, which uses NumPy on CPU and CuPy on CUDA.

    Example:
        >>> import warp as wp
        >>> import warp.ibm
        >>> plan = wp.ibm.PressureProjector(8)
        >>> rhs = wp.zeros((8, 8), dtype=wp.float64)
        >>> phi = wp.empty_like(rhs)
        >>> plan.poisson(rhs, phi)
        >>> phi.numpy().sum().item()
        0.0
    """

    def __init__(self, n, *, device: DeviceLike = None, inlet=False, backend: Literal["warp", "fft"] = "warp"):
        if type(n) is not int or n < 2 or type(inlet) is not bool:
            raise ValueError("Expected integer n >= 2 and boolean inlet")
        self.device = wp.get_device(device)
        self.n = n
        self.inlet = inlet
        self._spectral = None
        self._fft = None
        if backend == "warp":
            from warp._src.ibm.spectral import Spectral  # noqa: PLC0415

            self.xp = np
            self._spectral = Spectral(n, inlet, self.device)
            return
        if backend != "fft":
            raise ValueError("Expected fft or warp pressure backend")
        xp = np
        if self.device.is_cuda:
            try:
                import cupy as xp  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError("CUDA projection requires CuPy for your CUDA version") from exc
        self.xp = xp
        with self.scope():
            nx = 4 * n if inlet else n
            lam = -4 * (
                xp.sin(xp.pi * xp.fft.fftfreq(nx)[:, None]) ** 2 + xp.sin(xp.pi * xp.fft.rfftfreq(n)[None, :]) ** 2
            )
            lam[0, 0] = 1.0
            self.inverse = 1.0 / lam
            self.inverse[0, 0] = 0.0
            if self.device.is_cuda:
                self._fft = _FFTWorkspace(self)

    def scope(self):
        return _array_scope(self.device, self.xp)

    def view(self, a):
        return a.numpy() if self.xp is np else self.xp.from_dlpack(a)

    def solve(self, rhs):
        """Low-level FFT backend hook for NumPy or CuPy arrays."""
        if self._spectral is not None:
            raise TypeError("Use poisson(rhs, phi) with Warp arrays for the warp backend")
        xp = self.xp
        if self.inlet:
            # Odd about the outlet face, even about the inlet face.
            odd = xp.concatenate((rhs, -rhs[::-1]))
            rhs = xp.concatenate((odd, odd[::-1]))
        return xp.fft.irfft2(xp.fft.rfft2(rhs) * self.inverse, s=rhs.shape)[: self.n]

    def _check(self, tape, rhs, phi, *fields):
        if tape is not None and not isinstance(tape, wp.Tape):
            raise TypeError("Expected wp.Tape")
        # The pressure inverse has a custom adjoint. Recording the surrounding
        # kernels on a different tape silently drops that contribution.
        if tape is not wp._src.context.runtime.tape:
            raise ValueError("Pass the active Warp tape when recording a projection")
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
                raise ValueError(f"Expected contiguous float64 {shape} on {self.device}")
            if a.requires_grad != (tape is not None):
                raise ValueError("Pass the recording tape and enable gradients on every buffer, or disable both")
            for buf in (a, a.grad) if tape is not None else (a,):
                lo, hi = buf.ptr, buf.ptr + buf.size * 8
                if any(lo < end and start < hi for start, end in regions):
                    raise ValueError("Projection buffers must not overlap")
                regions.append((lo, hi))

    def _inverse(self, rhs, phi, *, add=False):
        if self._spectral is not None:
            self._spectral.apply(rhs, phi, add)
        elif self._fft is not None and wp.get_stream() is self._fft.stream:
            self._fft.apply(rhs, self.view(phi), add)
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

    def __call__(self, u, out, *, rhs, phi, tape=None):
        """Project (2,n,n) u into out. Retain divergence and pressure impulse."""
        self._check(tape, rhs, phi, u, out)
        with self.scope():
            wp.launch(flow.divergence, rhs.shape, inputs=[u, int(self.inlet)], outputs=[rhs])
            self._poisson(rhs, phi, tape)
            wp.launch(flow.correct, u.shape, inputs=[u, phi, int(self.inlet)], outputs=[out])
