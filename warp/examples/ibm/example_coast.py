# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two-way spin-down of a fixed-center sphere with one free rotational mode."""

import argparse
from contextlib import nullcontext

import numpy as np

import warp as wp
import warp.ibm
from warp.examples.ibm._volume import Field, PeriodicFlow, predict, real
from warp.examples.ibm.example_spin import sphere

Vector = wp.array[real]


@wp.kernel
def exchange(old: Vector, excess: Vector, reference: real, moments: Vector, new: Vector):
    inertia = excess[0] * reference
    new[0] = (inertia * old[0] + moments[0]) / (inertia + moments[1])


@wp.kernel
def rotate(mode: Field, omega: Vector, wall: Field):
    i, j, k = wp.tid()
    wall[i, j, k] = omega[0] * mode[i, j, k]


def simulate(excess=2.0, *, n=32, steps=32, gradient=False, audit=False, corotate=True):
    """Return equatorial speeds, final speed derivative and optional per-step balances.

    The fluid fills the whole box. Excess is rotor inertia divided by the
    inertia of a fluid sphere of equal radius, minus one. The initial fluid
    co-rotates inside the mask by default. All face masses are one.
    The initial speed scales as 1/n to keep the rotational Reynolds number fixed.
    """
    if not np.isfinite(excess) or excess <= 0 or n < 20 or n % 2 or steps < 1:
        raise ValueError("Use positive excess inertia, even n >= 20 and positive steps")
    flow = PeriodicFlow(n)
    radius = n / 5
    reference = 8 * np.pi * radius**5 / 15
    distance = wp.empty(flow.shape, dtype=wp.vec3d)
    mode = wp.empty_like(distance)
    wp.launch(sphere, flow.shape, inputs=[wp.array([radius], dtype=real)], outputs=[distance, mode])
    ratio = wp.array([excess], dtype=real, requires_grad=gradient)
    rates = [wp.array([0.08 * 32 / n / radius], dtype=real, requires_grad=gradient)]
    u = wp.zeros_like(mode, requires_grad=gradient)
    if corotate:
        initial_wall = wp.empty_like(mode)
        wp.launch(rotate, flow.shape, inputs=[mode, rates[0]], outputs=[initial_wall])
        wp.launch(
            wp.ibm.penalize_mac3d, flow.shape, inputs=[wp.zeros_like(mode), distance, initial_wall, 1.0], outputs=[u]
        )
        u = flow.project(u)
    balances = []
    tape = wp.Tape() if gradient else None
    with tape if gradient else nullcontext():
        for _ in range(steps):
            v = wp.empty_like(u)
            wp.launch(predict, flow.shape, inputs=[u, 0.08], outputs=[v])
            moments = wp.zeros(2, dtype=real, requires_grad=gradient)
            wp.launch(
                wp.ibm.accumulate_modal_moments_mac3d,
                flow.shape[:2],
                inputs=[v, distance, mode, 1.0],
                outputs=[moments],
            )
            omega = wp.empty_like(rates[0])
            wp.launch(exchange, 1, inputs=[rates[-1], ratio, reference, moments], outputs=[omega])
            wall = wp.empty_like(u)
            wp.launch(rotate, flow.shape, inputs=[mode, omega], outputs=[wall])
            masked = wp.empty_like(u)
            wp.launch(wp.ibm.penalize_mac3d, flow.shape, inputs=[v, distance, wall, 1.0], outputs=[masked])
            projected = flow.project(masked, tape)
            if audit:
                balances.append(
                    balance(
                        v.numpy(),
                        masked.numpy(),
                        projected.numpy(),
                        rates[-1].numpy()[0],
                        omega.numpy()[0],
                        excess * reference,
                    )
                )
            u = projected
            rates.append(omega)
    derivative = None
    if gradient:
        tape.backward(loss=rates[-1])
        derivative = radius * ratio.grad.numpy()[0]
    speeds = radius * np.array([w.numpy()[0] for w in rates])
    if not np.isfinite(speeds).all() or not np.isfinite(balances).all() or (gradient and not np.isfinite(derivative)):
        raise FloatingPointError("Nonfinite rotor state, balance or sensitivity")
    return speeds, derivative, np.asarray(balances)


def balance(v, masked, projected, old, new, inertia):
    """Reconstruct impulse and dissipation from face samples on the host."""
    n = len(v)
    r = np.arange(n) + 0.5 - n / 2
    delta = masked - v
    impulse = np.sum(r[:, None, None] * delta[..., 1] - r[None, :, None] * delta[..., 0])
    torque_error = impulse + inertia * (new - old)
    slip = v.copy()
    slip[..., 0] += new * r[None, :, None]
    slip[..., 1] -= new * r[:, None, None]
    loss = -np.sum(slip * delta) - 0.5 * np.sum(delta**2) + 0.5 * inertia * (new - old) ** 2
    projection_loss = 0.5 * np.sum((projected - masked) ** 2)
    change = 0.5 * (np.sum(projected**2 - v**2) + inertia * (new**2 - old**2))
    return torque_error, change + loss + projection_loss, loss, projection_loss


def design_inertia(target=0.5, initial=1.0, iterations=6, *, n=32):
    """Fit a positive excess inertia ratio at fixed diffusion time for grids divisible by eight."""
    if not (0 < target < 1 and initial > 0 and iterations >= 1):
        raise ValueError("Use a speed fraction in (0, 1), positive initial ratio and iterations")
    if n % 8:
        raise ValueError("Use a multiple of eight for the matched-time study")
    ratio = initial
    rows = []
    for _ in range(iterations):
        speeds, slope, _ = simulate(ratio, n=n, steps=n * n // 32, gradient=True)
        fraction = speeds[-1] / speeds[0]
        derivative = slope / speeds[0]
        rows.append((ratio, fraction, derivative))
        if abs(fraction - target) < 1e-8:
            return np.asarray(rows)
        if not np.isfinite(derivative) or derivative <= 1e-12:
            raise ArithmeticError("Expected a positive sensitivity")
        ratio = np.clip(ratio + (target - fraction) / derivative, 0.5 * ratio, 2 * ratio)
    raise RuntimeError("Inertia design did not reach the requested fraction")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with wp.ScopedDevice(args.device):
        speeds, slope, checks = simulate(gradient=True, audit=True)
        print("Initial and final speeds", speeds[[0, -1]])
        print("Derivative with respect to excess ratio", slope)
        print("Peak angular impulse and energy residuals", np.max(abs(checks[:, :2]), axis=0))
