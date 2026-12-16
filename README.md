# WarpFSI

Simulate flow, structural motion and immersed boundaries in NVIDIA Warp. Differentiate custom objectives with respect to loads, flow conditions, geometry and structural parameters. Keep your own arrays, time integrator, kernels, streams and `wp.Tape`. The included cylinder solver uses the same device functions.

## Install

Download the wheel from [v0.13.0](https://github.com/jkrescue/WarpFSI/releases/tag/v0.13.0) with repository access. In a Python 3.11+ environment run

```bash
python -m pip install --timeout 120 ./warp_fsi-0.13.0-py3-none-any.whl
```

All Warp kernels run on CPU or CUDA. The bundled FFT projector uses NumPy on CPU and needs CuPy on CUDA. For that workflow install the wheel with `[cu12]` or `[cu13]` matching your runtime, for example `python -m pip install './warp_fsi-0.13.0-py3-none-any.whl[cu13]'` for CUDA 13. HydroGym is optional.

## Forward simulation and parameter fitting

From a checkout with the wheel installed, run

```bash
warp-fsi init spin spin.json
warp-fsi run spin.json --output runs/spin
python -m examples.design --device cpu
```

[Parameter fitting](examples/design.py) combines Warp derivatives with NumPy BFGS updates. The default case fits stiffness and viscosity from a synthetic terminal velocity field and cylinder displacement. Run the following from the checkout. Append `--device cuda:0` for CUDA. The default projection uses Warp alone.

| Experiment | Command |
|---|---|
| Identify viscosity from periodic shear decay | `python -m examples.design --case fluid` |
| Identify stiffness from free vibration | `python -m examples.design --case solid` |
| Fit stiffness, viscosity and inlet speed | `python -m examples.design --case inlet --interval 7` |
| Optimize a fixed-area translating ellipse | `python -m examples.shape` |

The first two cases use analytical observations. Compare the estimate with both the continuous parameter and the discrete optimum. The joint fit uses noiseless simulated observations. [GB10 results and limitations](WarpFSI.md)

| Physics | Native operators |
|---|---|
| Flow | `flow.predict_viscosity`, `flow.predict_inlet`, `flow.Projector` |
| Structure | `structure.advance_material`, `structure.react_material` |
| Coupling | `ibm.ellipse_markers`, `structure.translation_gains`, `ibm.coupled_correction_cubic`, `coupled_step` |

Use FP64 arrays with `requires_grad=True` for design variables. Store [mass, damping, stiffness] in `material`, appending [inertia, angular damping, torsion] for rotation. Use positive effective mass, inertia and viscosity, nonnegative support coefficients and a stable time step. Compute the gain **inside** the tape so its sensitivity is included. The rotational gain uses a minimum of two effective masses and has a kink at equality.

`coupled_step` returns fresh Warp arrays. Pass the active tape during differentiation, or omit it for forward simulation. Supply your own loss kernel and call `tape.backward(loss=loss)`. The [gradient checks](tests/test_design.py) include independent fluid and structural cases.

### Long trajectories

Use `checkpointed` between tape scopes. The step function receives a global index, a tuple of state arrays and a local tape. It must return fresh arrays and leave its inputs unchanged. List shared differentiable arrays in `parameters` for gradient clearing.

```python
from warp_fsi import checkpointed

state = checkpointed(step, initial, steps, interval=16, tape=tape, parameters=params)
with tape:
    wp.launch(objective, 1, inputs=list(state), outputs=[loss])
tape.backward(loss=loss)
```

[Shape example](examples/shape.py) carries a running cost in the state. Use positive semiaxes, fixed marker count and per-marker arc weights for translation. Rotation is limited to disks. With the FFT dependencies installed, run `python -m examples.shape --independent --device cuda:0` to compare two designs in separate 21,600-step runs.

## Use Warp directly

This example computes one immersed-boundary correction for two stationary markers. It differentiates the sum of the grid impulses with respect to a shared gain. Set `device` to `"cuda:0"` for GPU execution.

```python
import warp as wp
from warp_fsi import ibm

wp.init()
device = "cpu"
with wp.ScopedDevice(device):
    grid = ibm.grid2d(origin=(0.0, 0.0), spacing=(1.0, 1.0))
    u = wp.ones((2, 32, 16), dtype=wp.float64)
    x = wp.array([[3.2, 4.1], [4.7, 5.3]], dtype=wp.float64)
    target = wp.zeros_like(x)
    gain = wp.array([0.5], dtype=wp.float64, requires_grad=True)
    sampled = wp.empty_like(x)
    impulse = wp.empty_like(x, requires_grad=True)
    delta = wp.zeros_like(u, requires_grad=True)
    valid = wp.empty(x.shape, dtype=wp.int32)

    ibm.validate_mac2d(u, x, sampled)
    ibm.validate_mac2d(delta, x, impulse, valid=valid)
    with wp.Tape() as tape:
        wp.launch(ibm.gather_mac2d, x.shape,
                  inputs=[u, x, grid], outputs=[sampled])
        wp.launch(ibm.direct_forcing, x.shape,
                  inputs=[sampled, target, gain], outputs=[impulse])
        wp.launch(ibm.scatter_add_mac2d, x.shape,
                  inputs=[x, impulse, grid], outputs=[delta, valid])

    assert valid.numpy().all()
    tape.backward(grads={delta: wp.ones_like(delta)})
    print(delta.numpy().sum(), gain.grad.numpy()[0])  # -2.0, -4.0
```

Replace `direct_forcing` with your own boundary law. For a fused `@wp.kernel`, call `ibm.mac_index`, `ibm.sample_linear_periodic_y` and `ibm.spread_add_linear_periodic_y` directly. [Runnable kernel and tape tests](tests/test_assembly.py) include a custom vector layout, gradients and CUDA graph replay.

## Assemble a time step

[examples/compose.py](examples/compose.py) couples a moving cylinder to the fluid and differentiates displacement cost with respect to three forces. Run `python examples/compose.py` from a checkout after installation. The example uses one correction per step to check integration. Increase the iteration count and check slip for physical studies.

- Launch `flow.predict` and `structure.advance` on your own buffers. Use `structure.move` for prescribed velocity.
- Project the velocity, apply `ibm.transverse_correction`, then launch `flow.add`, project again and update the body with `structure.react`.
- For a custom pressure solver, launch `flow.divergence` and `flow.correct` around it. The bundled equivalent inside a recording tape is

```python
from warp_fsi import flow

plan = flow.Projector(n, device=u.device, inlet=True, backend="warp")
with wp.Tape() as tape:
    plan(u, out, rhs=rhs, phi=phi, tape=tape)
```

Use distinct contiguous FP64 buffers on one device. Velocities have shape `(2,n,n)`, divergence and pressure impulse `(n,n)`. Enable gradients on all four buffers and use fresh outputs per call during recording. For forward use only, disable gradients and omit `tape`. Keep plan creation, launches and backward on one stream. The `warp` backend runs a direct spectral solve on CPU or CUDA without CuPy. Its work scales as O(n³). The default `fft` backend scales as O(n² log n) and uses temporary storage. The reference solver uses FFT.

## IBM data contract

- The 2D MAC operators use FP64 fields `(2, nx, ny)` and markers `(count, 2)`. Positions are physical coordinates. For component 0 the face offset is (0, ½), for component 1 it is (½, 0). Device sampling functions take component index coordinates.
- Only y wraps. All x neighbors must be in bounds. Gather returns NaN for an invalid component. Scatter skips that component and writes 0 to its validity flag. Check flags before consuming the result.
- Gather overwrites. Scatter adds to caller-owned storage. Clear it before a fresh accumulation and keep inputs and outputs separate. Metadata checks do not read coordinates.
- `direct_forcing` computes `gain * (target - sampled)` using one coefficient or one per marker. Include the appropriate quadrature and unit conversions. Scatter applies the transpose of interpolation. The application owns fluid updates, pressure projection and any further corrections.

## Moving boundaries and cubic interpolation

- Swap the gather and scatter pair together for `ibm.gather_cubic_mac2d` and `ibm.scatter_add_cubic_mac2d`. Catmull–Rom interpolation has continuous first derivatives and can overshoot. Its 4×4 stencil requires `1 <= x < nx - 2` in component index coordinates and `ny >= 4`.
- Launch `ibm.rigid_markers` with one thread per local offset. Pass single-element `wp.vec3d` arrays for pose (x, y, angle in radians) and velocity (vx, vy, angular speed). Use the resulting unwrapped positions and targets with either transfer pair. Accumulate the opposite impulse and moment in a zeroed three-element FP64 array with `ibm.rigid_reaction`.
- [Moving boundary and gradient tests](tests/test_cubic.py) cover all six pose and velocity components. Run `python examples/refinement.py --device cuda:0` with CuPy to compare interpolation errors, cylinder slip and pressure backends.

Use `wp.launch(ibm.slip_components, count, inputs=[sampled, target, normals], outputs=[slip])` for signed normal and tangential velocity errors. Pass unit normals and FP64 arrays of shape `(count, 2)`.

### Two translation axes

[Native assembly](examples/compose.py) accepts `trajectory([[0.1, 0.0], [0.0, -0.1]], axes="xy")`. Launch `structure.advance_xy` and `structure.react_xy` with two threads and `ibm.translation_correction` with shape `(markers, 2)`. Each body row is a `wp.vec2d` holding displacement and velocity. The two axes share mass, damping and stiffness.

### Circular wall with rotation

Use `structure.advance_rigid` and `structure.react_rigid` with three threads. Pass mass, damping and stiffness as `wp.vec3d` values ordered by x, y and angle. Append an angle/rate row to the body state. Launch `ibm.disk_correction_cubic` over `(marker_count, 2)` with three zeroed impulse entries. Markers lie on a circle centered at the grid midpoint before translation. The last impulse is torque integrated over the step. [Balance and gradient checks](tests/test_rotation.py)

## Reference simulations

```bash
warp-fsi check
warp-fsi init planar planar.json
warp-fsi run planar.json --device cuda:0 --output runs/planar
warp-fsi init feedback case.json
warp-fsi run case.json --output runs/first
warp-fsi run case.json --restart runs/first/state.npz --output runs/second
```

Set `"interpolation": "cubic"` inside the JSON `solver` object to opt in. The default is linear. Choose `cylinder`, `free`, `planar`, `spin` or `feedback` to generate an editable case. Each run saves its inputs, history, diagnostics, restart state and optional gradients. Use a fresh output directory. Restarted gradients cover the new window only.

The `planar` preset uses `mode="coupled", axes="xy"` and initial rows `[[x, vx], [y, vy]]`. Supply one force or feedback-gain pair per step, or scalar zero for free motion. Gradients have shape `(steps, 2)` for the time integral of x² + y². HydroGym observes `[x, vx, y, vy]`. The default `axes="y"` keeps scalar actions.

Run `warp-fsi init spin spin.json` followed by `warp-fsi run spin.json --output runs/spin` for a 600-step rotating disk. Use `axes="xyr"` with positive effective `inertia` and optional `torsion` and `angular_damping`. Actions are [Fx, Fy, torque]. HydroGym appends angle (rad) and angular velocity to the planar observation. The example cost adds angle² with unit weight in grid units. The raw IBM torque includes interior fluid effects.

Cylinder runs report `wall_slip` in `summary.json`. It samples 512 points on the updated physical circle independently of the forcing markers. Compare it with `diagnostics.slip` before choosing a marker spacing. [Wall study](results/wall.json)

## Validation

From a checkout, run `python -m pip install -e '.[test]'` and `python -m pytest -q --device cpu`. Add `--long-cases` to compare full cylinder trajectories. Validation covers CPU and NVIDIA GB10. Other GPU models, the vibration lock-in range and lift phase still need independent verification.

Run `python -m examples.validate --level 1 --device cpu` from the repository root. Select a level or use `--level all` for the [full report](results/benchmarks.json). For CUDA, install the matching CuPy extra and select `--device cuda:0`.

| Level | Case | Measure |
|---|---|---|
| 1 | Taylor–Green vortex | Velocity error and convergence order |
| 2 | Steady cylinder, Re 20 and 40 | Experimental wake length, grid and domain sensitivity |
| 3 | Vortex shedding, Re 100 | Experimental Strouhal number |
| 4 | Spring-mounted cylinder | Body and wake frequencies at eight reduced velocities |
| 5 | HydroGym control | RMS displacement and work from a shared restart |
| 6 | Moving cylinder, Re 100 | Transverse momentum, estimated lift phase, free response and gain derivatives |
| 7 | Two-axis cylinder, Re 100 | Mean offset, RMS motion and frequencies at reduced velocities 4, 6 and 8 (numerical regression) |
| 8 | Two-axis refinement | Diameter 8, 12 and 16 cells, plus a half-step check |
| 9 | Two-axis HydroGym control | Free and velocity-feedback responses from one restart |
| 10 | Rotating disk | Angular velocity, angular displacement, torque and slip |

Level 6 runs four long trajectories plus forced motion and feedback checks. Load estimates include the change in momentum of the fluid inside the cylinder. See [case definitions and limits](WarpFSI.md) before comparing phases.

[Methods and API (Chinese)](WarpFSI.md) · [Examples](examples/) · [Benchmark data](results/)
