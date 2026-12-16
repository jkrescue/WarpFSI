"""Stateful MAC flow with an optional transversely moving cylinder."""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import warp as wp

from . import _checkpoint, flow, ibm, structure
from ._projection import divergence
from .device import resolve


@dataclass(frozen=True)
class State:
    step: int
    time: float
    y: float
    velocity: float


@dataclass(frozen=True)
class PlanarState(State):
    x: float
    velocity_x: float


@dataclass(frozen=True)
class RigidState(PlanarState):
    angle: float
    omega: float


class Solver:
    """Unit spacing/density, default diameter n/4. Mass excludes displaced fluid in coupled mode.

    marker_spacing is the target arc length in cells. marker_phase shifts the
    first marker by a fraction of one arc interval.

    step and rollout advance the same state. Actions are transverse force
    (coupled, oscillator) or velocity held over a step (prescribed).
    For axes="xy", use paired forces or gains and initial [(x,vx),(y,vy)].
    For axes="xyr", append (angle, omega), supply inertia and use force/torque triples.
    The reference objective integrates the sum of squared displacements.
    """

    def __init__(
        self,
        *,
        mode="fixed",
        device="cuda:0",
        n=96,
        diameter=None,
        reynolds=40.0,
        inlet=False,
        iters=6,
        marker_spacing=1.5,
        marker_phase=0.0,
        interpolation="linear",
        advection="advective",
        dt=0.5,
        mass=None,
        damping=0.0,
        stiffness=1.0,
        initial=None,
        axes="y",
        inertia=None,
        angular_damping=0.0,
        torsion=0.0,
    ):
        if mode not in ("fluid", "fixed", "prescribed", "coupled", "oscillator"):
            raise ValueError("Unknown mode")
        if (
            type(n) is not int
            or not 16 <= n <= 768
            or type(iters) is not int
            or iters < 0
        ):
            raise ValueError("Require integer n in [16,768] and nonnegative iters")
        if mode in ("coupled", "prescribed") and not iters:
            raise ValueError("Moving boundaries require corrections")
        self.diameter = n / 4 if diameter is None else float(diameter)
        if (
            not 4 <= self.diameter <= n / 2
            or not np.isfinite(reynolds)
            or reynolds <= 0
        ):
            raise ValueError(
                "Require 4 <= diameter <= n/2 and positive Reynolds number"
            )
        if type(inlet) is not bool:
            raise ValueError("inlet must be boolean")
        if not 0.75 <= marker_spacing <= 1.5:
            raise ValueError("Marker spacing must be in [0.75, 1.5] grid cells")
        if advection not in ("advective", "conservative"):
            raise ValueError("Unknown advection scheme")
        if not 0 <= marker_phase < 1:
            raise ValueError("Marker phase must be a fraction in [0, 1)")
        if interpolation not in ("linear", "cubic"):
            raise ValueError("Unknown IBM interpolation")
        self.interpolation = interpolation
        self.marker_phase = float(marker_phase)
        self.advection = advection
        self.inlet = inlet
        self.device = resolve(device)
        self.mode, self.n, self.iters = mode, n, iters if mode != "fluid" else 0
        self.dynamic = mode in ("oscillator", "coupled")
        self.dt, self.c, self.k = dt, damping, stiffness
        self.mass = (
            (np.pi * (self.diameter / 2) ** 2 if mode == "coupled" else 1.0)
            if mass is None
            else mass
        )
        if axes not in ("y", "xy", "xyr") or (axes != "y" and mode != "coupled"):
            raise ValueError("Use axes='y' or axes='xy'/'xyr' with coupled dynamics")
        self.axes = axes
        self.ndof = len(axes)
        self.action_dtype = (wp.float64, wp.vec2d, wp.vec3d)[self.ndof - 1]
        self.inertia, self.angular_damping, self.torsion = (
            inertia,
            angular_damping,
            torsion,
        )
        self._advance, self._react, self._feedback = (
            (structure.advance, structure.react, structure.feedback),
            (structure.advance_xy, structure.react_xy, structure.feedback_xy),
            (structure.advance_rigid, structure.react_rigid, structure.feedback_rigid),
        )[self.ndof - 1]
        if self.ndof == 3:
            if (
                inertia is None
                or not np.isfinite([inertia, angular_damping, torsion]).all()
                or inertia <= 0
                or min(angular_damping, torsion) < 0
            ):
                raise ValueError(
                    "Provide positive inertia and nonnegative angular damping and torsion"
                )
        elif inertia is not None or angular_damping or torsion:
            raise ValueError("Rotation requires axes='xyr'")
        if initial is None:
            initial = np.zeros((self.ndof, 2) if self.ndof > 1 else 2)
        self.initial = np.asarray(initial, dtype=float).copy()
        if (
            self.initial.shape != ((self.ndof, 2) if self.ndof > 1 else (2,))
            or not np.isfinite(self.initial).all()
        ):
            raise ValueError("Expected (y,vy) or one (coordinate, rate) row per axis")
        if self.ndof > 1 and not self._valid_x(self.initial[0, 0]):
            raise ValueError("Initial cylinder exceeds the x stencil")
        if mode in ("fixed", "fluid") and np.any(self.initial):
            raise ValueError("Static cases use zero displacement and speed")
        if (
            not np.isfinite([dt, self.mass, self.c, self.k]).all()
            or min(dt, self.mass) <= 0
            or min(self.c, self.k) < 0
        ):
            raise ValueError("Invalid time step or structural parameters")
        self.reynolds = float(reynolds)
        self.nu = 0.1 * self.diameter / self.reynolds
        if mode != "oscillator" and dt * self.nu > 0.25:
            raise ValueError("Explicit diffusion stability limit exceeded")
        self.project = (
            None
            if mode == "oscillator"
            else flow.Projector(n, device=self.device, inlet=inlet)
        )
        self.xp = self.project.xp if self.project else np
        with self._scope():
            if self.project:
                self._scratch = self._buffers()
                self.count = round(np.pi * self.diameter / marker_spacing)
                theta = (
                    (np.arange(self.count) + self.marker_phase) * 2 * np.pi / self.count
                )
                points = n / 2 + self.diameter / 2 * np.stack(
                    [np.cos(theta), np.sin(theta)], axis=1
                )
                self.markers = wp.array(points, dtype=wp.float64)
        self.reset()

    def _scope(self):
        return self.project.scope() if self.project else wp.ScopedDevice(self.device)

    def _buffers(self):
        return tuple(
            wp.empty((self.n, self.n), dtype=wp.float64, requires_grad=True)
            for _ in range(2)
        )

    def _project(self, u, tape, *, final=True):
        out = wp.empty_like(u, requires_grad=tape is not None)
        rhs, phi = self._scratch
        self.project._launch(u, out, rhs, phi, tape, scratch=True)
        if final and self.inlet:
            self.project.outlet = (
                self.project.view(u)[0, -1] + 2 * self.project.view(phi)[-1]
            )
        return out

    def reset(self, *, field=None):
        """Restore the initial body and an optional divergence-free MAC velocity."""
        if field is not None:
            field = np.asarray(field, dtype=float)
            if (
                self.mode == "oscillator"
                or field.shape != (2, self.n, self.n)
                or not np.isfinite(field).all()
            ):
                raise ValueError("Expected a finite (2,n,n) MAC field")
            if self.inlet and not np.allclose(field[0, 0], 0.1, rtol=0, atol=1e-12):
                raise ValueError("Inlet speed must be 0.1")
        with self._scope():
            self.index = 0
            if self.inlet and self.mode != "oscillator":
                self.project.outlet = None
            self.q = wp.array(self.initial.reshape(self.ndof, 2), dtype=wp.vec2d)
            self.u = None
            if self.mode != "oscillator":
                self.u = wp.zeros((2, self.n, self.n), dtype=wp.float64)
                if field is None:
                    self.project.view(self.u)[0] = 0.1
                else:
                    self.u = wp.array(field, dtype=wp.float64)
                    self.u = self._project(self.u, None)
            self.impulses = []
            self.geometry = self.q

    def _valid_x(self, x):
        margin = 1 if self.interpolation == "cubic" else 0
        center = self.n / 2 + x
        radius = self.diameter / 2
        return center - radius >= margin + 0.5 and center + radius < self.n - 1 - margin

    @property
    def state(self):
        rows = self.q.numpy()
        y, v = rows[int(self.ndof > 1)]
        if self.ndof == 3:
            return RigidState(
                self.index,
                self.index * self.dt,
                float(y),
                float(v),
                *map(float, rows[0]),
                *map(float, rows[2]),
            )
        if self.ndof == 2:
            x, vx = rows[0]
            return PlanarState(
                self.index,
                self.index * self.dt,
                float(y),
                float(v),
                float(x),
                float(vx),
            )
        return State(self.index, self.index * self.dt, float(y), float(v))

    def _correction(self, u, q, gain, grad, *, at_state=False):
        delta = wp.zeros_like(u, requires_grad=grad)
        impulse = wp.zeros(max(2, self.ndof), dtype=wp.float64, requires_grad=grad)
        slip = wp.empty((self.count, 2), dtype=wp.float64)
        cubic = self.interpolation == "cubic"
        if self.ndof == 3:
            kernel = ibm.disk_correction_cubic if cubic else ibm.disk_correction
        elif self.ndof == 2:
            kernel = (
                ibm.translation_correction_cubic
                if cubic
                else ibm.translation_correction
            )
        else:
            kernel = (
                ibm.transverse_correction_cubic if cubic else ibm.transverse_correction
            )
        wp.launch(
            kernel,
            slip.shape,
            inputs=[
                u,
                self.markers,
                q if at_state else self.geometry,
                q,
                0.0 if at_state or self.mode == "prescribed" else self.dt,
                gain,
            ],
            outputs=[delta, impulse, slip],
        )
        return delta, impulse, slip

    def _step(self, a, i, tape):
        grad = tape is not None
        h = self.dt / 2
        self.geometry = self.q
        params = [self.mass, self.c, self.k, self.dt]
        if self.ndof == 3:
            params = [
                wp.vec3d(v, v, w)
                for v, w in zip(
                    params[:3], (self.inertia, self.angular_damping, self.torsion)
                )
            ] + [self.dt]
        q = self.q
        if self.dynamic:
            q = wp.empty_like(self.q, requires_grad=grad)
            wp.launch(
                self._advance,
                self.ndof,
                inputs=[self.q, a, i, *params],
                outputs=[q],
            )
        elif self.mode == "prescribed":
            q = wp.empty_like(self.q)
            wp.launch(structure.move, 1, inputs=[self.q, a, i, self.dt], outputs=[q])
            self.geometry = q
        self.impulses = []
        if self.u is not None:
            pred = wp.empty_like(self.u, requires_grad=grad)
            wp.launch(
                flow.predict,
                pred.shape,
                inputs=[
                    self.u,
                    self.nu,
                    self.dt,
                    int(self.inlet),
                    int(self.advection == "conservative"),
                ],
                outputs=[pred],
            )
            u = self._project(pred, tape, final=not self.iters)
            denom = self.mass + h * self.c + h * h * self.k
            gain = np.pi * self.diameter / self.count
            if self.mode == "coupled":
                if self.ndof == 3:
                    denom = min(
                        denom,
                        (self.inertia + h * self.angular_damping + h * h * self.torsion)
                        / (self.diameter / 2) ** 2,
                    )
                gain /= 1 + gain * self.count / denom
            for iteration in range(self.iters):
                delta, impulse, _ = self._correction(u, q, gain, grad)
                self.impulses.append(impulse)
                corrected = wp.empty_like(u, requires_grad=grad)
                wp.launch(flow.add, u.shape, inputs=[u, delta], outputs=[corrected])
                u = self._project(corrected, tape, final=iteration + 1 == self.iters)
                if self.mode == "coupled":
                    updated = wp.empty_like(q, requires_grad=grad)
                    wp.launch(
                        self._react,
                        self.ndof,
                        inputs=[q, impulse, *params],
                        outputs=[updated],
                    )
                    q = updated
            self.u = u
        self.q = q
        self.index += 1

    def step(self, action=None):
        if action is None:
            action = (0.0,) * self.ndof if self.ndof > 1 else 0.0
        return self.rollout([action])[0]

    def save(self, path):
        """Write a new, device-independent restart file."""
        with self._scope():
            _checkpoint.save(self, path)

    def load(self, path):
        """Restore physical state and diagnostics without re-projecting."""
        with self._scope():
            _checkpoint.load(self, path)
        return self.state

    def _capture(self):
        # State arrays are replaced, never mutated by a physical step.
        outlet = self.project.outlet if self.inlet and self.u is not None else None
        return self.index, self.q, self.u, self.geometry, self.impulses, outlet

    def _restore(self, frame):
        self.index, self.q, self.u, self.geometry, self.impulses, outlet = frame
        if self.inlet and self.u is not None:
            self.project.outlet = outlet

    def _advance_block(self, values, grad, feedback, seed=None, observer=None):
        a = wp.array(values, dtype=self.action_dtype, requires_grad=grad)
        cost = wp.zeros(1, dtype=wp.float64, requires_grad=grad)
        tape = wp.Tape() if grad else None
        with tape or nullcontext():
            for i in range(len(values)):
                if feedback:
                    force = wp.empty(1, dtype=self.action_dtype, requires_grad=grad)
                    wp.launch(
                        self._feedback,
                        1,
                        inputs=[self.q, a, i],
                        outputs=[force],
                    )
                    self._step(force, 0, tape)
                else:
                    self._step(a, i, tape)
                if observer is not None:
                    observer(self.index)
                if self.dynamic or self.mode == "prescribed":
                    wp.launch(
                        structure.displacement_cost,
                        self.ndof,
                        inputs=[self.q, self.dt],
                        outputs=[cost],
                    )
        if grad:
            final = [self.q] if self.u is None else [self.q, self.u]
            tape.backward(loss=cost, grads=dict(zip(final, seed)) if seed else None)
        return float(cost.numpy()[0]), a.grad.numpy().copy() if grad else None

    def _segmented(self, values, interval, feedback, observer):
        # Retain only block inputs. Rebuild one tape at a time in reverse order.
        frames = []
        total = 0.0
        for i in range(0, len(values), interval):
            frames.append((i, self.index, self.q, self.u))
            total += self._advance_block(
                values[i : i + interval], False, feedback, observer=observer
            )[0]
        terminal = self._capture()
        deriv = np.empty_like(values)
        seed = None
        while frames:
            i, self.index, q, u = frames.pop()
            self.q = wp.clone(q, requires_grad=True)
            self.u = wp.clone(u, requires_grad=True) if u is not None else None
            initial = [self.q] if u is None else [self.q, self.u]
            block = values[i : i + interval]
            _, deriv[i : i + interval] = self._advance_block(
                block, True, feedback, seed
            )
            seed = [a.grad for a in initial]
        self._restore(terminal)
        return total, deriv

    def rollout(
        self,
        actions,
        *,
        gradient=False,
        checkpoint_interval=None,
        feedback=False,
        observer=None,
    ):
        """Advance direct inputs or per-step damping gains F=-tanh(gain*v).
        Gradients refer to the supplied sequence. Sum for a shared gain.
        An optional read-only observer receives each forward step index once,
        including when checkpointing. It must not change solver state.
        """
        if type(feedback) is not bool or (feedback and not self.dynamic):
            raise ValueError("Feedback requires a dynamic body")
        values = np.asarray(actions, dtype=float)
        if (
            values.ndim != min(2, self.ndof)
            or (self.ndof > 1 and values.shape[1] != self.ndof)
            or not values.size
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Expected finite nonempty actions, shape (steps,) for y or (steps,ndof) for multiple axes"
            )
        if not self.dynamic and (
            gradient or (self.mode != "prescribed" and values.any())
        ):
            raise ValueError("Force and gradient require coupled or oscillator mode")
        if checkpoint_interval is not None and (
            not gradient
            or type(checkpoint_interval) is not int
            or checkpoint_interval < 1
        ):
            raise ValueError("A positive checkpoint_interval requires gradient=True")
        with self._scope():
            start = self._capture()
            try:
                if checkpoint_interval is not None:
                    integral, deriv = self._segmented(
                        values, checkpoint_interval, feedback, observer
                    )
                else:
                    # Gradient buffers belong to this window only.
                    if gradient:
                        self.q = wp.clone(self.q, requires_grad=False)
                        if self.u is not None:
                            self.u = wp.clone(self.u, requires_grad=False)
                    integral, deriv = self._advance_block(
                        values, gradient, feedback, observer=observer
                    )
                state = self.state
                if self.ndof > 1 and (
                    not self._valid_x(state.x)
                    or not np.isfinite(state.velocity_x)
                    or (
                        self.ndof == 3
                        and not np.isfinite([state.angle, state.omega]).all()
                    )
                ):
                    raise FloatingPointError(
                        "Invalid planar state or cylinder outside x stencil"
                    )
                if (
                    not np.isfinite([state.y, state.velocity, integral]).all()
                    or (gradient and not np.isfinite(deriv).all())
                    or (
                        self.u is not None
                        and not bool(self.xp.isfinite(self.project.view(self.u)).all())
                    )
                ):
                    raise FloatingPointError("Non-finite trajectory. Reduce dt.")
                return state, integral, deriv
            except Exception:
                self._restore(start)
                raise

    def reaction(self):
        """Raw marker impulse per time step, without an interior-fluid correction."""
        force = (
            sum((f.numpy() for f in self.impulses), np.zeros(max(2, self.ndof)))
            / self.dt
        )
        loads = dict(reaction_x=float(force[0]), reaction_y=float(force[1]))
        if self.ndof == 3:
            loads["torque"] = float(force[2])
        return loads

    def diagnostics(self):
        """slip uses the enforced markers; state_slip uses the updated geometry.
        Reactions are impulses per dt, without an interior-fluid correction.
        """
        if self.u is None:
            return {}
        with self._scope():
            u = self.project.view(self.u)
            residual = divergence(u)
            if self.inlet and self.project.outlet is not None:
                residual[-1] += self.project.outlet - u[0, 0]
            result = dict(
                max_div=float(self.xp.abs(residual).max()),
                mean_u=float(u[0].mean()),
                fluid_momentum_y=float(u[1].sum()),
            )
            if self.ndof > 1:
                result["fluid_momentum_x"] = float(u[0].sum())
            if self.mode != "fluid":
                slip = self._correction(self.u, self.q, 0.0, False)[2].numpy()
                if self.mode == "coupled":
                    physical = self._correction(
                        self.u, self.q, 0.0, False, at_state=True
                    )[2].numpy()
                    result["state_slip"] = float(
                        np.sqrt(np.mean(np.sum(physical**2, axis=1))) / 0.1
                    )
                result.update(
                    slip=float(np.sqrt(np.mean(np.sum(slip**2, axis=1))) / 0.1),
                    **self.reaction(),
                )
            return result

    def wall_slip(self, samples=512):
        """Sample the updated physical circle independently of the forcing points.

        Return RMS slip components divided by the reference speed (0.1).
        This host diagnostic does not modify state or participate in the tape.
        """
        if self.mode not in ("fixed", "prescribed", "coupled"):
            raise ValueError("Wall slip requires a cylinder")
        if type(samples) is not int or samples < 4:
            raise ValueError("Expected at least four wall samples")
        with wp.ScopedDevice(self.device):
            angle = np.arange(samples) * (2 * np.pi / samples)
            normal = np.column_stack((np.cos(angle), np.sin(angle)))
            state = self.state
            points = self.n / 2 + (self.diameter / 2) * normal
            points[:, 1] += state.y
            target = np.zeros_like(normal)
            target[:, 1] = state.velocity
            if self.ndof > 1:
                points[:, 0] += state.x
                target[:, 0] = state.velocity_x
            if self.ndof == 3:
                target += (
                    state.omega
                    * (self.diameter / 2)
                    * np.column_stack((-normal[:, 1], normal[:, 0]))
                )
            gather = (
                ibm.gather_cubic_mac2d
                if self.interpolation == "cubic"
                else ibm.gather_mac2d
            )
            velocity = wp.empty(normal.shape, dtype=wp.float64)
            slip = wp.empty_like(velocity)
            wp.launch(
                gather,
                normal.shape,
                inputs=[self.u, wp.array(points, dtype=wp.float64), ibm.grid2d()],
                outputs=[velocity],
                record_tape=False,
            )
            wp.launch(
                ibm.slip_components,
                samples,
                inputs=[
                    velocity,
                    wp.array(target, dtype=wp.float64),
                    wp.array(normal, dtype=wp.float64),
                ],
                outputs=[slip],
                record_tape=False,
            )
            a, b = np.sqrt(np.mean(np.square(slip.numpy()), axis=0)) / 0.1
            return dict(
                samples=samples,
                normal=float(a),
                tangential=float(b),
                total=float(np.hypot(a, b)),
            )

    def wake(self):
        """Return fixed-cylinder load coefficients and wake length in diameters."""
        if self.mode != "fixed" or not self.inlet:
            raise ValueError("Wake metrics require a fixed cylinder with an inlet")
        d = self.diameter
        diag = self.diagnostics()
        u = self.u.numpy()[0]
        line = u[:, (self.n - 1) // 2 : self.n // 2 + 1].mean(axis=1)
        start = (self.n + d) / 2
        crossings = np.flatnonzero(
            (line[:-1] < 0) & (line[1:] >= 0) & (np.arange(self.n - 1) >= start)
        )
        length = None
        if len(crossings) == 1 and self.reynolds < 80:
            k = crossings[0]
            length = float((k - line[k] / (line[k + 1] - line[k]) - start) / d)
        return dict(
            t=self.state.time * 0.1 / d,
            cd=diag["reaction_x"] / (0.005 * d),
            cl=diag["reaction_y"] / (0.005 * d),
            recirculation=length,
            slip=diag["slip"],
            div=diag["max_div"],
        )
