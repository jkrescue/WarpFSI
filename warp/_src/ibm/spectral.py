# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Separable direct pressure solve for small grids without a CUDA FFT library."""

import numpy as np

import warp as wp

Field = wp.array2d[wp.float64]


@wp.kernel
def _transform(basis: Field, src: Field, add: int, dst: Field):
    # Transpose the output so the next pass transforms the other axis.
    j, i = wp.tid()
    total = wp.float64(0.0)
    for k in range(src.shape[0]):
        total += basis[j, k] * src[k, i]
    if add == 1:
        total += dst[i, j]
    dst[i, j] = total


@wp.kernel
def _scale(src: Field, inverse: Field):
    i, j = wp.tid()
    src[i, j] = src[i, j] * inverse[i, j]


class Spectral:
    """Real orthonormal Hartley and DCT-IV bases. Single-stream scratch."""

    def __init__(self, n, inlet, device):
        def upload(a):
            return wp.array(a, dtype=wp.float64, device=device)

        i = np.arange(n, dtype=float)
        angles = 2 * np.pi * (np.outer(i, i) % n) / n
        self.y = upload((np.cos(angles) + np.sin(angles)) / np.sqrt(n))
        ky = np.sin(np.pi * i / n) ** 2
        if inlet:
            self.x = upload(np.sqrt(2 / n) * np.cos(np.pi * np.outer(i + 0.5, i + 0.5) / n))
            kx = np.sin(np.pi * (i + 0.5) / (2 * n)) ** 2
        else:
            self.x = self.y
            kx = ky
        lam = -4 * (kx[:, None] + ky[None, :])
        self.inverse = upload(np.divide(1.0, lam, out=np.zeros_like(lam), where=lam != 0))
        self.a = wp.empty_like(self.x)
        self.b = wp.empty_like(self.x)

    def apply(self, rhs, phi, add):
        # The transpose solve uses this same symmetric linear map. Internal
        # scratch never enters the caller's tape.
        def transform(basis, src, dst, accumulate=False):
            wp.launch(
                _transform,
                rhs.shape,
                inputs=[basis, src, int(accumulate)],
                outputs=[dst],
                record_tape=False,
            )

        transform(self.x, rhs, self.a)
        transform(self.y, self.a, self.b)
        wp.launch(_scale, rhs.shape, inputs=[self.b, self.inverse], record_tape=False)
        transform(self.x, self.b, self.a)
        transform(self.y, self.a, phi, add)
