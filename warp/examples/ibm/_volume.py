# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared periodic MAC discretization for the 3D immersed boundary examples."""

from contextlib import contextmanager

import numpy as np

import warp as wp
import warp.ibm

Field = wp.array3d[wp.vec3d]
real = wp.float64


@wp.func
def face(i: int, j: int, k: int, c: int, n: int):
    offset = real(0.5) * (real(1.0) - real(n))
    x = wp.vec3d(real(i) + offset, real(j) + offset, real(k) + offset)
    x[c] -= real(0.5)
    return x


@wp.func
def _at(u: Field, q: wp.vec3i):
    n = u.shape[0]
    return u[(q[0] + n) % n, (q[1] + n) % n, (q[2] + n) % n]


@wp.kernel
def predict(u: Field, nu: real, out: Field):
    """Forward Euler with conservative centered MAC fluxes, dt=dx=1.

    For constant transport velocity U, require |U|^2 <= 2 nu and 6 nu <= 1.
    This viscous example scheme is not intended for inviscid transport."""
    i, j, k = wp.tid()
    q = wp.vec3i(i, j, k)
    v = u[i, j, k]
    update = wp.vec3d()
    for a in range(3):
        e = wp.vec3i()
        e[a] = 1
        plus = _at(u, q + e)
        minus = _at(u, q - e)
        update += nu * (plus + minus - real(2.0) * v)
        for c in range(3):
            shift = wp.vec3i()
            shift[c] = 1
            low = real(0.5) * (v[a] + _at(u, q - shift)[a])
            high = real(0.5) * (plus[a] + _at(u, q + e - shift)[a])
            update[c] += real(0.5) * (low * (minus[c] + v[c]) - high * (v[c] + plus[c]))
    out[i, j, k] = v + update


class PeriodicFlow:
    """Cubic periodic MAC grid. The orthogonal projection is its own transpose."""

    def __init__(self, n):
        self.device = wp.get_device()
        self.shape = (n,) * 3
        if self.device.is_cuda:
            import cupy as xp  # noqa: PLC0415
        else:
            xp = np
        self.xp = xp
        with self.scope():
            angle = 2j * np.pi * xp.fft.fftfreq(n)
            delta = xp.exp(angle) - 1
            self.symbol = (delta[:, None, None], delta[None, :, None], delta[None, None, : n // 2 + 1])
            norm = sum(abs(d) ** 2 for d in self.symbol)
            norm[0, 0, 0] = 1.0
            self.inverse = 1.0 / norm

    @contextmanager
    def scope(self):
        with wp.ScopedDevice(self.device):
            if self.device.is_cuda:
                with self.xp.cuda.Device(self.device.ordinal), self.xp.cuda.ExternalStream(wp.get_stream().cuda_stream):
                    yield
            else:
                yield

    def project(self, u, tape=None):
        if tape is not wp._src.context.runtime.tape or (tape is not None and not u.requires_grad):
            raise ValueError("Projection requires the active Warp tape and a differentiable input when recording")
        if u.shape != self.shape or u.device != self.device or u.dtype != wp.vec3d:
            raise ValueError("Expected a matching cubic vec3d field on the flow device")
        out = wp.empty_like(u)

        def apply(src, dst, add):
            with self.scope():
                xp = self.xp
                view = xp.from_dlpack if self.device.is_cuda else lambda a: a.numpy()
                spectrum = xp.fft.rfftn(view(src), axes=(0, 1, 2))
                # D is the forward face difference. Remove D* (D D*)^-1 D u.
                div = sum(d * spectrum[..., c] for c, d in enumerate(self.symbol))
                phi = self.inverse * div
                for c, d in enumerate(self.symbol):
                    spectrum[..., c] -= d.conj() * phi
                result = xp.fft.irfftn(spectrum, s=self.shape, axes=(0, 1, 2))
                if add:
                    view(dst)[:] += result
                else:
                    view(dst)[:] = result

        apply(u, out, False)
        if tape is not None:
            tape.record_func(lambda: apply(out.grad, u.grad, True), [u, out])
        return out

    def step(self, u, nu, distance, wall, corrections, tape=None):
        v = wp.empty_like(u)
        wp.launch(predict, self.shape, inputs=[u, nu], outputs=[v])
        for _ in range(corrections):
            masked = wp.empty_like(v)
            wp.launch(wp.ibm.penalize_mac3d, self.shape, inputs=[v, distance, wall, 1.0], outputs=[masked])
            v = self.project(masked, tape)
        return v
