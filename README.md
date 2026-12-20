# Warp — Differentiable Immersed Boundaries

[![Warp](https://img.shields.io/badge/Warp-1.21.0.dev0-548000?style=flat-square&logo=nvidia&logoColor=white)](VERSION.md)
[![Python](https://img.shields.io/badge/Python-3.11%2B-326b9b?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Jupyter](https://img.shields.io/badge/Jupyter-14%20recipes-cc5116?style=flat-square&logo=jupyter&logoColor=white)](#gpu-recipes)
[![License](https://img.shields.io/badge/License-Apache%202.0-3768a6?style=flat-square)](LICENSE.md)

[Installation](#build) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [Fluid–structure interaction](#fluid-structure-interaction) · [Notebooks](#gpu-recipes) · [Examples](#running-examples) · [API](#api-guide) · [中文研究说明](recipes/README.md)

[![Two immersed hydrofoils with prescribed heave and pitch. Dots mark the moving boundaries. Colors show signed vorticity.](recipes/assets/tandem.gif)](recipes/05_tandem_foil_phase_and_wake_interference.ipynb)

**Tandem hydrofoils** · Re = 200 · 90° phase lag · [Reproduce the animation](recipes/05_tandem_foil_phase_and_wake_interference.ipynb)

This research build of [NVIDIA Warp](https://github.com/NVIDIA/warp/tree/40a8800023bc5cdd142bbaabe9dec658d2de853c) adds the immersed boundary method (IBM) for 2D fluid–structure interaction, prescribed 3D walls and a free single-axis rotor. Compose `warp.ibm` kernels with `wp.launch` and differentiate coupled steps with `wp.Tape`.

The 2D method represents a solid surface by moving markers on a fixed fluid grid. A marker samples the local fluid velocity. The difference from the wall velocity determines a correction, which is spread back to neighboring faces. In two-way coupling, the opposite impulse and its moment act on the body.

The 3D examples sample a signed distance field (SDF) at velocity faces. A smooth mask drives the velocity toward the prescribed wall. The tilted ring tests penetration and the spinning sphere differentiates a fluid measurement with respect to wall speed. The free rotor exchanges angular impulse with the fluid and uses the speed response to design its inertia.

Use the [Warp programming guide](https://nvidia.github.io/warp/) for arrays, kernels and automatic differentiation. The IBM kernels, examples and tests live in this research checkout.

**Accuracy limits.** The [analytical checks](recipes/README.md#精度与验证边界) separate velocity error from divergence and wall slip. In the 3D translating shear wave, centered transport gives 0.31% transverse velocity error at 64³ after a quarter-box transit. The default [Re = 100 cylinder](recipes/02_cylinder_drag_and_vortex_shedding.ipynb) overpredicts mean drag by about 21% against the selected numerical reference. The [long cylinder study](recipes/README.md#圆柱长时对照) shows how lift changes with the time step and IBM correction count. Validate loads separately for each geometry and boundary condition.

## Build

Use a fresh environment. This checkout builds `warp-lang` with `warp.ibm`. Installing `warp-lang` from PyPI alone omits these research kernels.

For Linux with CUDA, install [uv](https://docs.astral.sh/uv/), a C++ compiler, an NVIDIA driver and the CUDA toolkit with `nvcc` on your path.

```bash
git clone https://github.com/jkrescue/WarpFSI.git
cd WarpFSI
uv venv --python 3.12
source .venv/bin/activate
uv run build_lib.py
uv pip install -e .
# CUDA 13. For CUDA 12 use cupy-cuda12x instead.
uv pip install cupy-cuda13x
python -m unittest warp.tests.test_ibm
```

- **Linux ARM64** · Tested on GB10 with CUDA 13.0. Use this checkout for all fourteen recipes. The [previous wheel](https://github.com/jkrescue/WarpFSI/releases/tag/ibm-2026.12.1) predates the disk example.
- **Linux x86-64** · Build on the target machine using the same commands. Hardware validation is pending.
- **CPU only** · Skip CuPy, replace the build command with `uv run build_lib.py --no-cuda` and use `--device cpu` for the simulation scripts.

## Quickstart

**How much momentum does a stationary marker remove?** Start with unit velocity in both directions on an 8 × 8 staggered grid. The marker lies between faces. Each component of its impulse is `gain * (wall - sampled)`. The code below computes one correction and differentiates its sum with respect to the gain.

```python
import warp as wp
import warp.ibm

with wp.ScopedDevice("cuda:0"):
    grid = wp.ibm.make_grid_2d()
    u = wp.ones((2, 8, 8), dtype=wp.float64)
    x = wp.array([[3.25, 4.75]], dtype=wp.float64)
    wall = wp.zeros_like(x)
    sampled = wp.empty_like(x)
    gain = wp.array([0.5], dtype=wp.float64, requires_grad=True)
    impulse = wp.empty_like(x, requires_grad=True)
    delta = wp.zeros_like(u, requires_grad=True)
    valid = wp.empty(x.shape, dtype=wp.int32)

    with wp.Tape() as tape:
        wp.launch(wp.ibm.gather_mac2d, x.shape, inputs=[u, x, grid], outputs=[sampled])
        wp.launch(wp.ibm.compute_direct_forcing, x.shape, inputs=[sampled, wall, gain], outputs=[impulse])
        wp.launch(wp.ibm.scatter_add_mac2d, x.shape, inputs=[x, impulse, grid], outputs=[delta, valid])

    assert valid.numpy().all()
    tape.backward(grads={delta: wp.ones_like(delta)})
    print("Marker velocity", sampled.numpy())  # [[1. 1.]]
    print("Total correction", delta.numpy().sum())  # -1.0
    print("Gain derivative", gain.grad.numpy())  # [-2.]
```

The all-ones seed gives every face equal weight. The interpolation weights sum to one, so the total is `-2 * gain`. This example stops before pressure projection. [Notebook 01](recipes/01_marker_transfer_and_gain_gradient.ipynb) adds a custom wall law inside a Warp kernel and checks its derivative with central differences.

## Benchmarks

[Methods and results](warp/examples/benchmarks/IBM.md) · [Raw timings](warp/examples/benchmarks/ibm/replay.json) · [Comparison data](warp/examples/benchmarks/ibm/comparison.csv) · [Gradient check](warp/examples/benchmarks/IBM.md#gradient-check)

### Speed and accuracy

How much time does CUDA graph replay save for the same immersed boundary update? The baseline launches each Warp kernel directly. Both paths use FP64 and integrate a rotating annulus to the same physical time. The error column compares tangential velocity with an independent radial diffusion solution.

**NVIDIA GB10 · CUDA 13 · shared GPU · 20 Dec 2026**

Median of six alternating pairs per grid. Lower time and error are better.

| Grid | Steps | Direct | CUDA graph | Speedup | Relative L2 error |
|---|---:|---:|---:|---:|---:|
| 192² | 800 | 0.4401 s | 0.3718 s | 1.18× | 2.905% |
| 384² | 1,600 | 1.3329 s | 1.1758 s | 1.13× | 1.315% |
| 768² | 3,200 | 10.0776 s | 9.6237 s | 1.05× | 0.616% |

```bash
python -m warp.examples.benchmarks.benchmark_ibm --gap 32 64 128
```

### External solver comparison

[![Historical GB10 study comparing warm time, tangential error and wall velocity error on three grids](warp/examples/benchmarks/ibm/comparison.png)](warp/examples/benchmarks/IBM.md#external-baselines)

The [19 Dec comparison](warp/examples/benchmarks/IBM.md#external-baselines) used an earlier Warp-IBM revision with per-step host diagnostics. Warp-IBM had the smallest tangential error and VIVSIM the smallest wall error on all three grids. XLB used a 3D slab with adjusted IBM settings. Its wall error stayed near 25%. The configurations differ in workload and precision, so their times do not establish an equal-accuracy speed ranking.

### Differentiable design

- **Gradient accuracy.** Against centered differences at a log step of 0.001, the relative differences were 8.29e−6 for stiffness and 9.60e−8 for damping. [Run the check](warp/examples/benchmarks/IBM.md#gradient-check).
- **Long-term response.** The lowest startup objective failed the late period check. An intermediate design passed and reduced later mean square displacement by 29.2% at this operating point. [Inspect the trajectories](warp/examples/benchmarks/IBM.md#spring-mounted-cylinder) or [run Notebook 14](recipes/14_cylinder_support_design_and_validation.ipynb).

## Fluid-structure interaction

**Can a lateral force and a torque reduce disk vibration?** The disk moves in x and y and rotates against a torsional spring. IBM transfers fluid impulses to all three coordinates. The objective combines lateral displacement, rim travel and actuator effort.

[![Disk motion and the normal and tangential wall directions](recipes/assets/disk.png)](recipes/07_disk_force_and_torque_control.ipynb)

Run this independent example after installation. It uses the [disk recipe](warp/examples/ibm/example_damping.py) to assemble `wp.ibm.advance_coupled` and record the trajectory on a Warp tape.

```python
import numpy as np
import warp.ibm
from warp.examples.ibm.example_damping import STEPS, optimize, simulate

plan = warp.ibm.PressureProjector(48, inlet=True, device="cuda:0")
control = np.zeros((STEPS, 2))  # lateral force and torque divided by radius
passive = simulate(plan, control, gradient=True)
print("Final x, y, angle", passive.positions[-1])
print("Derivatives at index 8", passive.gradient[8])

control = optimize(plan)
active = simulate(plan, control)
print(f"Cost {passive.cost:.4f} -> {active.cost:.4f}")
```

The 96-step GB10 run gives approximately `3.2633 -> 2.1313`. The input acts on the support. The positions and velocities are solved at every step. [Notebook 07](recipes/07_disk_force_and_torque_control.ipynb) compares zero and finite coupling, checks wall slip and torque, and replays the controls at half the time step.

## GPU recipes

After the [CUDA build](#build), launch JupyterLab from the checkout. Open any notebook in [`recipes/`](recipes/) with the current Python kernel and run all cells. Each starts independently on `cuda:0`. Allow several minutes for the wake studies and at least 600 MiB of temporary space for the foil comparison. The extended grid study in 02 adds seven long runs.

```bash
uv pip install jupyterlab ipykernel matplotlib
python -m jupyterlab
```

| Notebook | IBM calculation | Check |
|---|---|---|
| [<img src="recipes/assets/transfer.png" width="265" alt="Marker transfer">](recipes/01_marker_transfer_and_gain_gradient.ipynb)<br>[01 · Marker transfer and gain gradients](recipes/01_marker_transfer_and_gain_gradient.ipynb) | Move a marker across staggered faces | Check work conservation, interpolation error and the gain derivative |
| [<img src="recipes/assets/cylinder.png" width="265" alt="Cylinder wake">](recipes/02_cylinder_drag_and_vortex_shedding.ipynb)<br>[02 · Cylinder drag and vortex shedding](recipes/02_cylinder_drag_and_vortex_shedding.ipynb) | Compute drag, lift and shedding at Re = 100 | Compare with published values and vary grid and time step |
| [<img src="recipes/assets/airfoil.png" width="265" alt="Oscillating airfoil">](recipes/03_naca0018_pitch_heave_and_loads.ipynb)<br>[03 · Pitch, heave and foil loads](recipes/03_naca0018_pitch_heave_and_loads.ipynb) | Prescribe heave and pitch of a NACA 0018 section | Check wall velocity, resolve slip and inspect phase-dependent reaction |
| [<img src="recipes/assets/viv.png" width="265" alt="Vortex-induced vibration">](recipes/04_cylinder_vibration_and_wake_frequency.ipynb)<br>[04 · Vibration and wake synchronization](recipes/04_cylinder_vibration_and_wake_frequency.ipynb) | Release a spring-mounted cylinder at three reduced velocities | Compare displacement and wake frequency with dry support frequency |
| [<img src="recipes/assets/foils.png" width="265" alt="Tandem hydrofoils">](recipes/05_tandem_foil_phase_and_wake_interference.ipynb)<br>[05 · Tandem foil wake interference](recipes/05_tandem_foil_phase_and_wake_interference.ipynb) | Simulate two moving walls in a common wake | Compare phase-aligned reactions for 0° and 90° lag |
| [<img src="recipes/assets/ellipse.png" width="265" alt="Shape optimization">](recipes/06_ellipse_vibration_shape_optimization.ipynb)<br>[06 · Shape optimization for vibration reduction](recipes/06_ellipse_vibration_shape_optimization.ipynb) | Reduce squared motion at fixed area | Verify the constrained derivative and vary marker density |
| [<img src="recipes/assets/disk.png" width="265" alt="Active vibration control">](recipes/07_disk_force_and_torque_control.ipynb)<br>[07 · Disk force and torque control](recipes/07_disk_force_and_torque_control.ipynb) | Control translation and spin through force and torque | Measure normal and tangential slip and replay at half the time step |
| [<img src="recipes/assets/inverse.png" width="265" alt="Parameter recovery">](recipes/08_identify_stiffness_viscosity_and_inflow.ipynb)<br>[08 · Joint parameter identification](recipes/08_identify_stiffness_viscosity_and_inflow.ipynb) | Fit two displacements and 160 downstream velocity components | Check sensitivity to noise, including a 46.80% viscosity error in one trial |
| [<img src="recipes/assets/screen.png" width="265" alt="Vortex impact">](recipes/09_vortex_impact_on_slotted_screen.ipynb)<br>[09 · Vortex impact on a slotted screen](recipes/09_vortex_impact_on_slotted_screen.ipynb) | Compare a free dipole, a solid barrier and an opening | Balance screen impulse against fluid momentum and track downstream enstrophy |
| [<img src="recipes/assets/mixer.png" width="265" alt="Stirred tank">](recipes/10_baffled_tank_rotor_work_and_swirl.ipynb)<br>[10 · Rotor work and tank swirl](recipes/10_baffled_tank_rotor_work_and_swirl.ipynb) | Start a paddle inside smooth and baffled vessels | Check torque against wall power and compare annular rotation |
| [<img src="recipes/assets/torus.png" width="265" alt="Tilted ring and axial velocity section">](recipes/11_tilted_torus_surface_leakage.ipynb)<br>[11 · Tilted torus and surface leakage](recipes/11_tilted_torus_surface_leakage.ipynb) | Resolve a 3D viscous startup with an implicit wall | Check normal slip at 6,144 points and compare three grids |
| [<img src="recipes/assets/spin.png" width="265" alt="Spinning sphere and exterior sensors">](recipes/12_spinning_sphere_speed_inference.ipynb)<br>[12 · Spinning sphere speed inference](recipes/12_spinning_sphere_speed_inference.ipynb) | Infer equatorial speed from exterior swirl | Verify the full derivative and perturb the observation |
| [<img src="recipes/assets/coast.png" width="265" alt="Opposite angular impulses and speed decay">](recipes/13_free_rotor_inertia_design.ipynb)<br>[13 · Free rotor inertia design](recipes/13_free_rotor_inertia_design.ipynb) | Let fluid torque slow a sphere on a fixed shaft | Audit impulse and energy, verify inertia sensitivity and transfer a design to 96³ |
| [<img src="recipes/assets/support_response.png" width="265" alt="Late cylinder displacement">](recipes/14_cylinder_support_design_and_validation.ipynb)<br>[14 · Spring and damper design](recipes/14_cylinder_support_design_and_validation.ipynb) | Differentiate a two-way cylinder response | Check feasible derivatives and compare two late windows |

## Running examples

From the checkout, run any simulation below. The first two commands form a pair. The first writes 72 flow snapshots to a new directory and the second renders the animation. The remaining examples print their numerical results. The FFT examples and benchmarks require [CuPy](#build) on GPU.

```bash
python -m warp.examples.ibm.example_tandem runs/tandem --device cuda:0
python -m warp.examples.ibm.plot_tandem runs/tandem runs/tandem.gif
python -m warp.examples.ibm.example_cylinder --device cuda:0 --domain 32 --cubic
python -m warp.examples.ibm.example_cylinder --device cuda:0 --reduced-velocity 6
python -m warp.examples.ibm.example_mixer --device cuda:0
python -m warp.examples.ibm.example_identify --device cuda:0
python -m warp.examples.ibm.example_shape --device cuda:0
python -m warp.examples.ibm.example_damping --device cuda:0
python -m warp.examples.ibm.example_torus --device cuda:0
python -m warp.examples.ibm.example_spin --device cuda:0
python -m warp.examples.ibm.example_coast --device cuda:0
```

## API guide

| Task | Warp entry points | Convention |
|---|---|---|
| Define a staggered grid | [`make_grid_2d`](warp/_src/ibm/transfer.py) | Face velocities have shape `(2, nx, ny)`. Positions and impulses have shape `(markers, 2)`. |
| Exchange momentum | [`gather_mac2d`, `compute_direct_forcing`, `scatter_add_mac2d`](warp/_src/ibm/transfer.py) | Zero the increment before accumulation. Pair cubic gather with cubic scatter. Keep the full stencil inside x. |
| Prescribe a 3D wall | [`solid_fraction`, `penalize_mac3d`](warp/_src/ibm/volume.py) | Three lower-face samples per cell in `wp.vec3d`. Use negative distance inside and positive smoothing half-width. |
| Exchange 3D modal momentum | [`accumulate_modal_moments_mac3d`](warp/_src/ibm/volume.py) | Launch over (nx, ny) with a unit-speed wall field and a zeroed pair of FP64 sums. See [rotor exchange](warp/examples/ibm/example_coast.py). |
| Advance the 2D fluid | [`predict_velocity`](warp/_src/ibm/flow.py), [`PressureProjector`](warp/_src/ibm/projection.py) | Reuse one projector per stream. The optional FFT backend requires CuPy on CUDA. |
| Couple a support | [`advance_coupled`](warp/_src/ibm/step.py) | One position–rate pair per coordinate. Reuse one gain array or supply one row per [correction](recipes/README.md#逐次修正系数). Pass the active tape when differentiating. |
| Recompute long trajectories | [`integrate_checkpointed`](warp/_src/ibm/replay.py) | Return fresh arrays each step and keep forward and backward on the same stream. |

[Public API](warp/ibm.py) · [Numerical tests](warp/tests/test_ibm.py) · [Warp source baseline](https://github.com/NVIDIA/warp/tree/40a8800023bc5cdd142bbaabe9dec658d2de853c)

## Scope

The marker solver uses FP64 face velocities on a 2D grid with periodic y. Pressure projection defaults to Warp. The foil cases prescribe motion. The vibration cases solve the body response. The coupled examples use lumped structural models. Inversion uses synthetic data. Experimental validation is pending.

The [3D examples](warp/examples/ibm/_volume.py) use a uniform periodic cube, centered momentum fluxes, forward Euler stepping and FFT projection (CuPy on GPU, NumPy on CPU). Recipes 11–12 prescribe the wall motion. Recipe 13 solves one rotational degree of freedom with positive excess inertia. Adaptive grids, general six-degree-of-freedom motion and validated hydrodynamic loads are outside these examples.

Record `git rev-parse HEAD` with results because this build retains the upstream version number.

## License

[Apache-2.0](LICENSE.md) · [Third-party licenses](licenses)

<details>
<summary>Dependency notices and NVIDIA license terms</summary>

This project will download and install additional third-party open source software projects.
Review the license terms of these open source projects before use.

### Building from Source

When building Warp from source using the `build_lib.py` script, the build process automatically
downloads [NVIDIA libmathdx](https://developer.nvidia.com/cublasdx-downloads). Pre-built Warp
packages (e.g., from PyPI) already include libmathdx statically linked into the library binaries.
In both cases, libmathdx is governed by the
[NVIDIA Software License Agreement](licenses/libmathdx-LICENSE.txt).

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external
materials. Those retrieved materials are not distributed with this software and are governed solely
by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and
complying with all applicable terms, conditions, and licenses, and for verifying the security,
integrity and suitability of any retrieved materials for your specific use case. This software is
provided "AS IS", without warranty of any kind. The author makes no representations or warranties
regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or
legal consequences from your use or inability to use this software or any retrieved materials. Use
this software and the retrieved materials at your own risk.

### Bundled CUDA Toolkit Components

Pre-built Warp packages statically link the following NVIDIA CUDA Toolkit components into the library
binaries: NVRTC, the CUDA runtime, nvPTXCompiler, and nvJitLink. Warp's repository and packages also
include the libdevice bitcode library (`warp/native/libdevice/libdevice.10.bc`). These components are
governed by the
[NVIDIA Software License Agreement and CUDA Supplement](licenses/cuda-LICENSE.txt).

Licenses for other third-party code included in Warp are in the
[licenses](licenses) directory.

### Optional cuTile Dependencies

The experimental cuTile interoperability module (`warp.experimental.cutile`) relies on optional
dependencies that are not bundled in Warp's wheels or source distribution. Users install them
explicitly through pip, either individually or through the `warp-lang[cutile]` extra. Pip handles
the installation; Warp uses the installed packages and tools without downloading or installing
them itself.

The cuTile packages themselves, [cuda-tile](https://pypi.org/project/cuda-tile/) and
[cuda-tile-preview](https://pypi.org/project/cuda-tile-preview/), are open source (Apache-2.0).
They depend on the following NVIDIA proprietary CUDA Toolkit components, which are governed by the
[NVIDIA Software License Agreement and CUDA Supplement](licenses/cuda-LICENSE.txt):

- [nvidia-cuda-crt](https://pypi.org/project/nvidia-cuda-crt/)
- [nvidia-cuda-nvcc](https://pypi.org/project/nvidia-cuda-nvcc/)
- [nvidia-cuda-runtime](https://pypi.org/project/nvidia-cuda-runtime/)
- [nvidia-cuda-tileiras](https://pypi.org/project/nvidia-cuda-tileiras/)
- [nvidia-nvjitlink](https://pypi.org/project/nvidia-nvjitlink/)
- [nvidia-nvvm](https://pypi.org/project/nvidia-nvvm/)

</details>
