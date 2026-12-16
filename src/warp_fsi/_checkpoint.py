"""Portable restart data. No pickle or device handles in the file format."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import warp as wp


def signature(s):
    # Keep the 0.4 signature for its original discretization.
    options = {}
    if s.ndof > 1:
        options["axes"] = s.axes
    if s.ndof == 3:
        options["rotation"] = list(
            map(float, (s.inertia, s.angular_damping, s.torsion))
        )
    if s.mode != "oscillator" and s.advection != "advective":
        options["advection"] = s.advection
    if s.mode in ("fixed", "coupled", "prescribed"):
        if s.interpolation != "linear":
            options["interpolation"] = s.interpolation
        if s.count != round(np.pi * s.diameter / 1.5):
            options["markers"] = s.count
        if s.marker_phase:
            options["phase"] = s.marker_phase
    fields = [
        1,
        s.mode,
        s.n,
        s.iters,
        s.diameter,
        s.reynolds,
        s.inlet,
        float(s.dt),
        float(s.mass),
        float(s.c),
        float(s.k),
        s.initial.tolist(),
    ]
    if options:
        fields.append(options)
    return json.dumps(fields, allow_nan=False)


def save(s, path):
    outlet = None if not s.inlet or s.u is None else s.project.outlet
    payload = dict(
        config=signature(s),
        step=s.index,
        q=s.q.numpy(),
        geometry=s.geometry.numpy(),
        u=s.u.numpy() if s.u is not None else np.empty(0),
        outlet=s.xp.asnumpy(outlet)
        if outlet is not None and s.xp is not np
        else (outlet if outlet is not None else np.empty(0)),
        impulses=np.asarray([f.numpy() for f in s.impulses]).reshape(
            -1, max(2, s.ndof)
        ),
    )
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            np.savez(tmp, **payload)
            tmp.flush()
            os.fsync(tmp.fileno())
            # Atomic publication without overwriting an existing restart.
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def load(s, path):
    with np.load(path, allow_pickle=False) as data:
        if data["config"].item() != signature(s):
            raise ValueError("Incompatible checkpoint configuration")
        step = data["step"].item()
        if type(step) is not int or step < 0:
            raise ValueError("Invalid step")
        fluid = s.mode != "oscillator"
        shapes = dict(
            q=(s.ndof, 2),
            geometry=(s.ndof, 2),
            u=(2, s.n, s.n) if fluid else (0,),
            impulses=(s.iters if fluid and step else 0, max(2, s.ndof)),
            outlet=(0,),
        )
        if s.inlet and fluid and (step or data["outlet"].size):
            shapes["outlet"] = (s.n,)
        fields = {}
        for name, shape in shapes.items():
            a = data[name]
            if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
                raise ValueError(f"Invalid checkpoint field {name}")
            fields[name] = a
    if s.ndof > 1 and not all(
        s._valid_x(fields[key][0, 0]) for key in ("q", "geometry")
    ):
        raise ValueError("Invalid checkpoint x position")
    # Commit only after all fields have been validated and transferred.
    q = wp.array(fields["q"], dtype=wp.vec2d)
    geometry = wp.array(fields["geometry"], dtype=wp.vec2d)
    u = wp.array(fields["u"], dtype=wp.float64) if fluid else None
    impulses = [wp.array(x, dtype=wp.float64) for x in fields["impulses"]]
    if s.inlet and fluid:
        s.project.outlet = (
            s.xp.asarray(fields["outlet"]) if fields["outlet"].size else None
        )
    s.index, s.q, s.geometry, s.u, s.impulses = step, q, geometry, u, impulses
