# Warp — Differentiable Immersed Boundaries

[![Warp](https://img.shields.io/badge/Warp-1.21.0.dev0-548000?style=flat-square&logo=nvidia&logoColor=white)](VERSION.md)
[![Python](https://img.shields.io/badge/Python-3.11%2B-326b9b?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Jupyter](https://img.shields.io/badge/Jupyter-14%20recipes-cc5116?style=flat-square&logo=jupyter&logoColor=white)](#gpu-recipes)
[![License](https://img.shields.io/badge/License-Apache%202.0-3768a6?style=flat-square)](LICENSE.md)

[Installation](#build) · [Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [Fluid–structure interaction](#fluid-structure-interaction) · [Gallery](#simulation-gallery) · [Notebooks](#gpu-recipes) · [Examples](#running-examples) · [API](#api-guide) · [中文研究说明](recipes/README.md)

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
    gather, scatter = wp.ibm.get_transfer_kernels("peskin4")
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
        wp.launch(gather, x.shape, inputs=[u, x, grid], outputs=[sampled])
        wp.launch(wp.ibm.compute_direct_forcing, x.shape, inputs=[sampled, wall, gain], outputs=[impulse])
        wp.launch(scatter, x.shape, inputs=[x, impulse, grid], outputs=[delta, valid])

    assert valid.numpy().all()
    tape.backward(grads={delta: wp.ones_like(delta)})
    print("Marker velocity", sampled.numpy())  # [[1. 1.]]
    print("Total correction", delta.numpy().sum())  # -1.0
    print("Gain derivative", gain.grad.numpy())  # [-2.]
```

The all-ones seed gives every face equal weight. The interpolation weights sum to one, so the total is `-2 * gain`. This example stops before pressure projection. [Notebook 01](recipes/01_marker_transfer_and_gain_gradient.ipynb) implements quadratic drag on a moving porous screen and checks the impulse derivative against an analytic expression and central differences for all three kernels.

### Choosing a 2D transfer kernel

`wp.ibm.get_transfer_kernels` pairs velocity interpolation with its transpose for spreading. Select the pair once before stepping. The example uses direct forcing. Replace `compute_direct_forcing` with your own Warp kernel to change the force law independently.

| Basis | Faces per component | Properties |
|---|---:|---|
| `linear` | 2 × 2 | Local bilinear interpolation, nonnegative weights |
| `catmull_rom` | 4 × 4 | Interpolates nodal values exactly, allows negative weights |
| `peskin4` | 4 × 4 | [Peskin's regularized delta](https://doi.org/10.1017/S0962492902000077), nonnegative weights, smooths even at nodes |

Keep the full stencil inside x. The y direction wraps periodically. Supply quadrature and cell-volume factors in the spread values when required. For `advance_coupled`, use `basis="peskin4"` to change the default Catmull–Rom pair. Omit the legacy `cubic` flag when specifying `basis`.

## Benchmarks

[Methods and results](warp/examples/benchmarks/IBM.md) · [Raw timings](warp/examples/benchmarks/ibm/replay.json) · [Comparison data](warp/examples/benchmarks/ibm/comparison.csv) · [Gradient check](warp/examples/benchmarks/IBM.md#gradient-check)

### External solver comparison

**GB10 · 3 flow cases + 1 operator test.** Only the rotating annulus has three-way timings. All results are archived measurements from earlier revisions.

**B01b · Rotating annulus startup.** A moving inner wall drives fluid initially at rest. The stationary outer wall tests leakage and slip. The table compares time to the same physical endpoint and accuracy against an independent radial solution.

| Test condition | Configuration |
|---|---|
| Hardware | NVIDIA GB10, shared GPU · driver 580.126.09 · 19 Dec 2026 |
| Physics | Re = 40 · radius ratio 0.5 · νt/H² = 0.025 · 4 IBM corrections per step |
| Scale | Gap H = 32 / 64 / 128 cells · in-plane grid = 6H × 6H · 800 / 1,600 / 3,200 steps |
| Timing | 1 warmup per process · 6 synchronized runs per solver and grid · all solver orders · in-loop diagnostics included |
| Baselines | **VIVSIM** (JAX, D2Q9, FP64 state) sets 1× at each grid. **Autodesk XLB** uses native Warp IBM (D3Q27, FP32). |
| Tested implementation | Warp-IBM 037f4de · 2D staggered projection · cubic transfer · FP64 |

**↓ Lower is better · ↑ Higher is better.** Relative rate = VIVSIM median time / solver median time at the same in-plane grid. A value of 0.50× means twice the elapsed time. Error columns are percentages. Torque uses absolute bias.

![Rotating annulus on GB10. Median time with interquartile range and three error metrics by in-plane grid. Lower is better in all panels.](warp/examples/benchmarks/ibm/comparison.png)

| Grid | Solver | Median [Q1, Q3] s ↓ | Relative rate ↑ | Tangential L2 ↓ | Wall RMS/U ↓ | Abs. torque bias ↓ |
|---|---|---:|---:|---:|---:|---:|
| 192² | Warp-IBM | 0.6343 [0.6319, 0.6348] | 0.285× | 2.905% | 2.148% | 0.702% |
| 192² | VIVSIM | 0.1809 [0.1802, 0.1817] | 1.000× | 14.180% | 1.538% | 3.572% |
| 192² | XLB | 4.6480 [4.6086, 4.6900] | 0.039× | 14.260% | 24.975% | 15.972% |
| 384² | Warp-IBM | 1.7055 [1.6995, 1.7212] | 0.671× | 1.315% | 1.098% | 0.360% |
| 384² | VIVSIM | 1.1442 [1.1414, 1.1484] | 1.000× | 6.917% | 0.782% | 1.766% |
| 384² | XLB | 28.7819 [28.7645, 28.8647] | 0.040× | 14.370% | 24.950% | 20.937% |
| 768² | Warp-IBM | 11.8915 [11.8377, 11.9415] | 1.212× | 0.616% | 0.554% | 0.195% |
| 768² | VIVSIM | 14.4181 [14.3217, 14.4280] | 1.000× | 3.302% | 0.398% | 0.878% |
| 768² | XLB | 200.8860 [200.7230, 201.0054] | 0.072× | 19.661% | 24.950% | 23.151% |

VIVSIM was faster on the two smaller grids and had the smallest wall residual at every resolution. Warp-IBM had the lowest flow and torque errors at every resolution. **Equal in-plane size does not imply equal work.** XLB ran a 3D slab with eight physical and eight halo planes. Its defaults failed the coarse-grid check. The reported configuration used relaxation 0.25 and tolerance 0.

**Time to meet all three error limits ↓** · Lowest measured median among passing grids. A dash means no tested grid passed. The thresholds are exploratory and apply separately to each error.

| Maximum error per metric | Warp-IBM | VIVSIM | XLB |
|---|---:|---:|---:|
| ≤ 5% | 0.6343 s (192²) | 14.4181 s (768²) | — |
| ≤ 2% | 1.7055 s (384²) | — | — |
| ≤ 1% | 11.8915 s (768²) | — | — |

**Peak unified memory** · No comparable measurement across solvers. [Solver revisions, error definitions and limitations](warp/examples/benchmarks/IBM.md#external-baselines) · [CSV with signed torque bias](warp/examples/benchmarks/ibm/comparison.csv)

### Additional IBM checks

| Archived test | Warp-IBM | VIVSIM (JAX) | Quantity |
|---|---:|---:|---|
| B01 · Startup Couette, Re = 32, 64² | 1.031% | 3.691% | Velocity profile relative L2 ↓ |
| B01 · Startup Couette, Re = 32, 128² | 0.495% | 1.807% | Velocity profile relative L2 ↓ |
| B01 · Startup Couette, Re = 32, 256² | 0.241% | 0.844% | Velocity profile relative L2 ↓ |
| B02 · Fixed cylinder, Re = 100, 1024² | 1.46772 | 1.43555 | Mean drag coefficient |
| B02 · Fixed cylinder, Re = 100, 1024² | 0.17131 | 0.16755 | Lift Strouhal number |
| B03 · Flapping wing, 768², 32 poses | 2.120 ms | 6.618 ms | Batch time ↓ · transfers only |

The cylinder values are observables, not errors. The time steps and outlets differed. XLB has no corresponding measurements in this table. [Additional test conditions and caveats](warp/examples/benchmarks/IBM.md#additional-ibm-checks)

### Warp-only acceleration

How much time does CUDA graph replay save for the same immersed boundary update? The baseline launches each Warp kernel directly. Both paths use FP64 and integrate a rotating annulus to the same physical time. The error column compares tangential velocity with an independent radial diffusion solution.

**NVIDIA GB10 · CUDA 13 · shared GPU · 20 Dec 2026**

Six alternating pairs per grid. Speedup = median direct time / median CUDA graph time. This separate run excludes host diagnostics and uses a different revision from B01b.

| Grid | Steps | Direct (baseline) ↓ | CUDA graph ↓ | Speedup ↑ | Relative L2 error ↓ |
|---|---:|---:|---:|---:|---:|
| 192² | 800 | 0.4401 s | 0.3718 s | 1.18× | 2.905% |
| 384² | 1,600 | 1.3329 s | 1.1758 s | 1.13× | 1.315% |
| 768² | 3,200 | 10.0776 s | 9.6237 s | 1.05× | 0.616% |

```bash
python -m warp.examples.benchmarks.benchmark_ibm --gap 32 64 128 --basis catmull_rom
```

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

### Simulation gallery

Choose a preview to open the notebook. Paired fields use the same color scale and time step. The response curves show simulated histories. The support design preview includes the candidate that failed the period check.

| Flow and boundaries | Motion and design |
|:---:|:---:|
| [<img src="recipes/assets/animations/03.gif" width="430" alt="Pitch and heave">](recipes/03_naca0018_pitch_heave_and_loads.ipynb)<br>[03 · Pitch and heave](recipes/03_naca0018_pitch_heave_and_loads.ipynb) | [<img src="recipes/assets/animations/04.gif" width="430" alt="Flow-induced vibration">](recipes/04_cylinder_vibration_and_wake_frequency.ipynb)<br>[04 · Flow-induced vibration](recipes/04_cylinder_vibration_and_wake_frequency.ipynb) |
| [<img src="recipes/assets/animations/09.gif" width="430" alt="Vortex impact">](recipes/09_vortex_impact_on_slotted_screen.ipynb)<br>[09 · Vortex impact](recipes/09_vortex_impact_on_slotted_screen.ipynb) | [<img src="recipes/assets/animations/10.gif" width="430" alt="Paddle mixer">](recipes/10_baffled_tank_rotor_work_and_swirl.ipynb)<br>[10 · Paddle mixer](recipes/10_baffled_tank_rotor_work_and_swirl.ipynb) |
| [<img src="recipes/assets/animations/11.gif" width="430" alt="Tilted torus">](recipes/11_tilted_torus_surface_leakage.ipynb)<br>[11 · Tilted torus](recipes/11_tilted_torus_surface_leakage.ipynb) | [<img src="recipes/assets/animations/14.gif" width="430" alt="Support design">](recipes/14_cylinder_support_design_and_validation.ipynb)<br>[14 · Support design](recipes/14_cylinder_support_design_and_validation.ipynb) |

[All 14 animated recipes](recipes/README.md#动态案例) · [Render the previews](recipes/README.md#复现动画) · [Benchmark protocol](warp/examples/benchmarks/IBM.md)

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

[Build a custom immersed boundary law](docs/domain_modules/ibm.rst) · Write a normal-drag kernel for an inclined screen, pair it with grid transfers and verify the gradient of the total impulse.

| Task | Warp entry points | Convention |
|---|---|---|
| Define a staggered grid | [`make_grid_2d`](warp/_src/ibm/transfer.py) | Face velocities have shape `(2, nx, ny)`. Positions and impulses have shape `(markers, 2)`. |
| Exchange momentum | [`gather_mac2d`, `compute_direct_forcing`, `scatter_add_mac2d`](warp/_src/ibm/transfer.py) | Zero the increment before accumulation. Use the same basis for both transfers. Keep the full stencil inside x. |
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
