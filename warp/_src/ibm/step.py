# SPDX-FileCopyrightText: Copyright (c) 2026 WarpFSI contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional composition of native Warp operators. No persistent solver state."""

import math

import warp as wp
from warp._src.ibm import flow, structure, transfer


def advance_coupled(
    plan,
    u,
    q,
    markers,
    forces,
    index,
    material,
    nu,
    gain,
    dt,
    *,
    tape=None,
    iters=6,
    cubic=None,
    basis: transfer._Basis | None = None,
    conservative=True,
    inlet_speed=None,
):
    """Advance a translating boundary or rotating disk and return fresh (velocity, body) Warp arrays.

    Choose the transfer basis with "linear", "catmull_rom" (default) or
    "peskin4". The existing cubic flag selects Catmull-Rom when true and
    linear when false. Supply at most one of basis and cubic.

    q has one (y), two (x,y) or three (x,y,angle) vec2d rows of position
    and rate. Use FP64 force rows in that order. material holds [m,c,k]
    and optionally [I,angular_damping,torsion]. Pass a positive viscosity
    and a gain from wp.ibm.compute_coupling_gain as one-element arrays.
    Translations also accept per-marker wp.ibm.compute_marker_gains.
    To vary the gain by correction, supply an array of shape (iters, 1)
    or, for translations, (iters, marker_count). Row i is the full gain
    for correction i, including quadrature weights. Pass the active tape
    when recording. Values remain on device.
    """
    if basis is not None and cubic is not None:
        raise ValueError("Supply either basis or cubic, not both")
    if basis is None:
        basis = "catmull_rom" if cubic is None or cubic else "linear"
    _, _, kernel = transfer._select_transfer(basis)
    n = plan.n
    dim = q.shape[0]
    if dim not in (1, 2, 3) or type(iters) is not int or iters < 1 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Expected 1-3 coordinates, positive dt and at least one correction")
    if type(index) is not int or not 0 <= index < forces.shape[0] or not markers.shape[0]:
        raise ValueError("Invalid force index or empty marker set")
    if q.dtype != wp.vec2d or q.shape != (dim,) or q.device != plan.device:
        raise ValueError("Expected one vec2d per coordinate on the plan device")
    scheduled = gain.ndim == 2
    width = markers.shape[0] if dim != 3 and gain.ndim and gain.shape[-1] != 1 else 1
    gain_shape = (iters, width) if scheduled else (width,)
    for a, shape in (
        (u, (2, n, n)),
        (markers, (markers.shape[0], 2)),
        (forces, (forces.shape[0], dim)),
        (material, (6 if dim == 3 else 3,)),
        (nu, (1,)),
        (gain, gain_shape),
    ):
        if a.device != plan.device or a.shape != shape or a.dtype != wp.float64:
            raise ValueError(f"Expected {shape} on {plan.device} with FP64 entries")
    if inlet_speed is not None and (
        not plan.inlet
        or inlet_speed.shape != (1,)
        or inlet_speed.dtype != wp.float64
        or inlet_speed.device != plan.device
    ):
        raise ValueError("inlet_speed requires an inlet plan and a single FP64 value")
    grad = tape is not None

    def project(field):
        rhs = wp.empty((n, n), dtype=wp.float64, requires_grad=grad)
        out = wp.empty_like(field, requires_grad=grad)
        plan(field, out, rhs=rhs, phi=wp.empty_like(rhs), tape=tape)
        return out

    with wp.ScopedDevice(plan.device):
        body = wp.empty_like(q, requires_grad=grad)
        pred = wp.empty_like(u, requires_grad=grad)
        wp.launch(
            structure.advance_material,
            dim,
            inputs=[q, forces, index, material, dt],
            outputs=[body],
        )
        wp.launch(
            flow.predict_viscosity if inlet_speed is None else flow.predict_inlet,
            u.shape,
            inputs=[
                u,
                nu,
                dt,
                int(plan.inlet) if inlet_speed is None else inlet_speed,
                int(conservative),
            ],
            outputs=[pred],
        )
        fluid = project(pred)
        for i in range(iters):
            delta = wp.zeros_like(u, requires_grad=grad)
            impulse = wp.zeros(max(2, dim), dtype=wp.float64, requires_grad=grad)
            slip = wp.empty_like(markers, requires_grad=False)
            wp.launch(
                kernel,
                markers.shape,
                inputs=[fluid, markers, q, body, dt, gain[i] if scheduled else gain],
                outputs=[delta, impulse, slip],
            )
            # The inlet plan reconstructs the outlet predictor on each call.
            # Only project the increment so zero forcing leaves the flow unchanged.
            increment = project(delta)
            corrected = wp.empty_like(u, requires_grad=grad)
            wp.launch(flow.add_velocity_increment, u.shape, inputs=[fluid, increment], outputs=[corrected])
            fluid = corrected
            updated = wp.empty_like(body, requires_grad=grad)
            wp.launch(
                structure.react_material,
                dim,
                inputs=[body, impulse, material, dt],
                outputs=[updated],
            )
            body = updated
    return fluid, body
