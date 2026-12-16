# GPU recipes

Follow the [installation steps](../README.md#installation) in a source checkout. Run commands from the repository root. Start `python -m jupyterlab` for interactive runs. GitHub displays the notebooks as read-only previews.

For a quick installation check, start with **02**. For custom Warp kernels, start with **03**. Run the defaults before changing inputs. Numerical checks below apply to the supplied parameters. Use fresh output paths for each CLI run.

## Cylinder wake

[01 · Notebook](notebooks/01_wake.ipynb) · [Plot code](plot_wake.py)

1. Generate the two-axis cylinder case at Re = 100. Inspect the diameter, time step and sampling interval in the JSON.
2. Run all 21,600 steps and render the final vorticity field and transverse motion.

```bash
warp-fsi init planar planar.json
warp-fsi run planar.json --device cuda:0 --output runs/planar
python -m examples.plot_wake runs/planar --output runs/wake.png
```

3. In `history.csv`, keep steps above 10,800. Divide the transverse displacement by the diameter and take the root mean square. Expect **0.39275 ± 0.001**. Check that the final maximum divergence is below 1e-10.

## Rotating disk

[02 · Notebook](notebooks/02_spin.ipynb) · [Case implementation](../src/warp_fsi/case.py)

1. Run the [quick start](../README.md#quick-start) once. Inspect angular velocity and torque in `runs/spin/history.csv`.
2. Continue from the saved state for another 600 steps.

```bash
warp-fsi run spin.json --device cuda:0 --restart runs/spin/state.npz --output runs/next
```

3. Check that the second run starts at step 600 and ends at 1,200. The notebook tests continuity at a fixed horizon by comparing two 300-step runs with one 600-step run, including final fields and accumulated cost.

## Native IBM

[03 · Notebook](notebooks/03_ibm.ipynb) · [Warp assembly](compose.py)

1. In the notebook, interpolate face velocities at the marker, compute the target velocity correction and spread it to an empty grid. Check all stencil validity flags.
2. Differentiate the impulse with `wp.Tape`. The derivative with respect to gain should be **−4**. Compare with a centered finite difference.
3. Apply the same operators in a three-step trajectory. Expect a cost near **0.027773** and three finite control derivatives.

```bash
python -m examples.compose --device cuda:0
```

## Analytical data

[04 · Viscosity](notebooks/04_viscosity.ipynb) · [05 · Stiffness](notebooks/05_stiffness.ipynb) · [Inverse problems](design.py)

1. Generate a terminal observation from sine-wave decay (viscosity 0.04) or free vibration (stiffness 0.5, mass 2).
2. Fit each parameter over 32 steps. Replay seven steps per block during differentiation.

```bash
python -m examples.design --case fluid --device cuda:0 --interval 7
python -m examples.design --case solid --device cuda:0 --interval 7
```

3. Compare the estimates with the discrete solutions, approximately **0.040456** and **0.500081**. Double the step count at fixed duration in the notebooks. The fluid grid still contributes spatial error even when the terminal loss is near zero.

## Joint inversion

[06 · Notebook](notebooks/06_inlet.ipynb) · [Coupled fit](design.py)

1. Use the synthetic terminal velocity field and two displacements from the 24-step cylinder simulation.
2. Estimate stiffness, viscosity and inlet speed together.

```bash
python -m examples.design --case inlet --device cuda:0 --interval 7
```

3. Expect **[1, 0.02, 0.1]** within 1e-5 relative tolerance. Omit `--interval 7` to compare with a full tape. This test uses noiseless observations from the same numerical model.

## Shape design

[07 · Notebook](notebooks/07_shape.ipynb) · [Optimization](shape.py)

1. Start with a circle of radius 4. Increase one semiaxis and decrease the other by the reciprocal factor.
2. Run the short optimization and check that the product of the semiaxes stays at 16. The cost should fall from about **43.41 to 39.07**.

```bash
python -m examples.shape --device cuda:0
```

3. For the separate Re = 100 study, fit shape and stiffness together, then evaluate both designs from uniform flow. Repeat with diameters 8 and 16 to compare with the [three saved results](../results/adjoint.json).

```bash
python -m examples.shape --independent --diameter 12 --device cuda:0
```

## Checkpointing

[08 · Notebook](notebooks/08_checkpointing.ipynb) · [Profiler](profile_rollout.py)

1. Keep the GPU idle and run each mode in a fresh process. Use the same grid and horizon throughout.

```bash
for mode in forward full segmented; do
  python -m examples.profile_rollout "$mode" --shape --device cuda:0 \
    --n 64 --steps 64 --interval 8 --repeats 3
done
```

2. Compare costs across all modes and gradients between full and segmented runs. The notebook checks gradients with relative tolerance 1e-8 and absolute tolerance 1e-10.
3. Change only the checkpoint interval. Compare median runtime and memory on the same GPU. Small cases may see little benefit from replay.

## Tandem hydrofoils

[09 · Notebook](notebooks/09_tandem.ipynb) · [Warp simulation](tandem.py) · [Renderer](plot_tandem.py)

1. Set up two NACA 0018 sections on a 448 × 448 MAC grid. The pivots are 2.5 chords apart. The rear foil lags by 90°. Both follow prescribed heave (0.48 chord amplitude) and pitch (38° amplitude) about the quarter chord. Fluid loads do not alter the motion.
2. Run eight periods at Re = 200. Each step updates marker positions and velocities with `rigid_markers`, then repeats the gather, direct forcing, scatter and projection sequence four times. Reserve about 225 MiB for the last period.

```bash
python -m examples.tandem runs/tandem --device cuda:0
python -m examples.plot_tandem runs/tandem runs/tandem.gif
```

3. Inspect the last 72 log entries. On GB10, the mean of the RMS marker slip divided by inlet speed was 0.0190 and the maximum interior divergence was below 1e-12. These checks measure boundary enforcement and incompressibility. They do not validate thrust or efficiency.
4. Follow a vortex from the front foil to the rear in the [animation](../results/validation/tandem.gif). Red and blue encode opposite signs of vorticity scaled by chord over inlet speed. Short strokes follow instantaneous flow. Mint dots show every second marker and the background grid shows every fifth mesh line.

## IBM data contract

- The 2D MAC operators use FP64 fields `(2, nx, ny)` and markers `(count, 2)`. Positions are physical coordinates. For component 0 the face offset is (0, ½), for component 1 it is (½, 0). Device sampling functions take component index coordinates.
- Only y wraps. All x neighbors must be in bounds. Gather returns NaN for an invalid component. Scatter skips that component and writes 0 to its validity flag. Check flags before consuming the result.
- Gather overwrites. Scatter adds to caller-owned storage. Clear it before a fresh accumulation and keep inputs and outputs separate. Metadata checks do not read coordinates.
- `direct_forcing` computes `gain * (target - sampled)` using one coefficient or one per marker. Include the appropriate quadrature and unit conversions. Scatter applies the transpose of interpolation. The application owns fluid updates, pressure projection and any further corrections.

## Moving boundaries and cubic interpolation

- Swap the gather and scatter pair together for `ibm.gather_cubic_mac2d` and `ibm.scatter_add_cubic_mac2d`. Catmull–Rom interpolation has continuous first derivatives and can overshoot. Its 4×4 stencil requires `1 <= x < nx - 2` in component index coordinates and `ny >= 4`.
- Launch `ibm.rigid_markers` with one thread per local offset. Pass single-element `wp.vec3d` arrays for pose (x, y, angle in radians) and velocity (vx, vy, angular speed). Use the resulting unwrapped positions and targets with either transfer pair. Accumulate the opposite impulse and moment in a zeroed three-element FP64 array with `ibm.rigid_reaction`.
- [Moving boundary and gradient tests](../tests/test_cubic.py) cover all six pose and velocity components. Run `python examples/refinement.py --device cuda:0` with CuPy to compare interpolation errors, cylinder slip and pressure backends.

Use `wp.launch(ibm.slip_components, count, inputs=[sampled, target, normals], outputs=[slip])` for signed normal and tangential velocity errors. Pass unit normals and FP64 arrays of shape `(count, 2)`.

### Two translation axes

[Native assembly](compose.py) accepts `trajectory([[0.1, 0.0], [0.0, -0.1]], axes="xy")`. Launch `structure.advance_xy` and `structure.react_xy` with two threads and `ibm.translation_correction` with shape `(markers, 2)`. Each body row is a `wp.vec2d` holding displacement and velocity. The two axes share mass, damping and stiffness.

### Circular wall with rotation

Use `structure.advance_rigid` and `structure.react_rigid` with three threads. Pass mass, damping and stiffness as `wp.vec3d` values ordered by x, y and angle. Append an angle/rate row to the body state. Launch `ibm.disk_correction_cubic` over `(marker_count, 2)` with three zeroed impulse entries. Markers lie on a circle centered at the grid midpoint before translation. The last impulse is torque integrated over the step. [Balance and gradient checks](../tests/test_rotation.py)
