# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Spin up a four-blade paddle in a circular vessel with optional baffles."""

import argparse

import numpy as np

import warp as wp
import warp.ibm


class PeriodicFlow:
    """Forward-only workspace for prescribed marker motion on a periodic MAC grid.

    Use inside a single ScopedDevice. Unit time step, density and grid spacing.
    Pass one marker per unit length. An empty boundary gives the free-flow control.
    """

    def __init__(self, initial, count, viscosity, corrections=4, *, basis="catmull_rom"):
        self.gather, self.scatter = wp.ibm.get_transfer_kernels(basis)
        n = initial.shape[1]
        if initial.shape != (2, n, n) or corrections < 1 or not 0 < viscosity < 0.25:
            raise ValueError("Expected square MAC data, positive corrections and 0 < viscosity < 0.25")
        self.nu = viscosity
        self.corrections = corrections
        self.plan = wp.ibm.PressureProjector(n, inlet=False, backend="fft")
        self.grid = wp.ibm.make_grid_2d()
        self.u = wp.array(initial, dtype=wp.float64)
        self.tmp = wp.empty_like(self.u)
        self.rhs = wp.empty((n, n), dtype=wp.float64)
        self.phi = wp.empty_like(self.rhs)
        self.points = wp.empty((count, 2), dtype=wp.float64)
        self.target = wp.empty_like(self.points)
        self.sample = wp.empty_like(self.points)
        self.impulse = wp.empty_like(self.points)
        self.valid = wp.empty(self.points.shape, dtype=wp.int32)
        self.gain = wp.ones(1, dtype=wp.float64)

    def project(self, src=None, dst=None):
        self.plan(self.tmp if src is None else src, self.u if dst is None else dst, rhs=self.rhs, phi=self.phi)

    def step(self, points, velocity):
        """Advance by one step. Return impulses on the fluid and post-projection slip."""
        shape = self.points.shape
        if points.shape != shape or velocity.shape != shape:
            raise ValueError("Marker count changed")
        total = np.zeros(shape)
        if shape[0]:
            self.points.assign(points)
            self.target.assign(velocity)
        self._advance(total)
        if not shape[0]:
            return total, total.copy()
        if not self.valid.numpy().all():
            raise ArithmeticError("Incomplete marker stencil")
        wp.launch(self.gather, shape, [self.u, self.points, self.grid], [self.sample])
        return total, self.sample.numpy() - velocity

    def step_device(self):
        """Advance without host diagnostics, using the current points and target buffers.

        Populate both buffers before stepping. Check valid after synchronization for
        fixed geometry. Use step for per-step stencil checks, impulses and slip.
        """
        self._advance(None)

    def _advance(self, total):
        shape = self.points.shape
        wp.launch(wp.ibm.predict_velocity, self.u.shape, [self.u, self.nu, 1.0, 0, 1], [self.tmp])
        self.project()
        if not shape[0]:
            return
        # The forward-only path can accumulate into the projected field.
        # Alternate scratch and output without changing captured buffer addresses.
        src, dst = self.u, self.tmp
        for _ in range(self.corrections):
            wp.launch(self.gather, shape, [src, self.points, self.grid], [self.sample])
            wp.launch(wp.ibm.compute_direct_forcing, shape, [self.sample, self.target, self.gain], [self.impulse])
            if total is not None:
                total += self.impulse.numpy()
            wp.launch(self.scatter, shape, [self.points, self.impulse, self.grid], [src, self.valid])
            self.project(src, dst)
            src, dst = dst, src
        if src is not self.u:
            wp.copy(self.u, src)


def blades(inner, outer, angle):
    """Four radial lines with midpoint markers, relative to the shaft."""
    phi = angle + np.arange(4) * np.pi / 2
    directions = np.column_stack((np.cos(phi), np.sin(phi)))
    return (directions[:, None, :] * (np.arange(inner, outer) + 0.5)[None, :, None]).reshape(-1, 2)


def vessel(baffled):
    theta = np.arange(440) * (2 * np.pi / 440)
    wall = 70 * np.column_stack((np.cos(theta), np.sin(theta)))
    return np.vstack((wall, blades(49, 69, np.pi / 4))) if baffled else wall


def simulate(device="cuda:0", *, baffled=True, steps=2400, corrections=4):
    """Return time, torque on fluid, work, bulk angular speed ratio and slip, plus snapshots."""
    n = 192
    period = 1200
    omega = 2 * np.pi / period
    x, y = np.indices((n, n)) + 0.5 - n / 2
    r2 = x * x + y * y
    region = (r2 > 38**2) & (r2 < 48**2)
    wall = vessel(baffled)
    history, snapshots = [], []
    work = 0.0
    with wp.ScopedDevice(device):
        flow = PeriodicFlow(np.zeros((2, n, n)), len(wall) + 128, 0.06, corrections)
        for step in range(1, steps + 1):
            rotor = blades(4, 36, omega * step)
            points = np.vstack((rotor, wall)) + n / 2
            target = np.zeros_like(points)
            target[: len(rotor)] = omega * np.column_stack((-rotor[:, 1], rotor[:, 0]))
            impulse, slip = flow.step(points, target)
            power = np.sum(target * impulse)
            work += power
            if step % 10 == 0 or step == steps:
                u, v = flow.u.numpy()
                angular = x * (v + np.roll(v, -1, axis=1)) / 2 - y * (u + np.roll(u, -1, axis=0)) / 2
                ratio = angular[region].sum() / (omega * r2[region].sum())
                error = np.sqrt(np.mean(np.sum(slip**2, axis=1))) / (omega * 36)
                history.append((step / period, power / omega, work, ratio, error))
                if step % (period // 2) == 0 or step == steps:
                    snapshots.append((flow.u.numpy().copy(), points))
    return np.array(history).T, snapshots


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    for baffled in (False, True):
        history, _ = simulate(args.device, baffled=baffled)
        print("Baffled", baffled, "work, final swirl ratio, slip", history[2:, -1])
