# Warp — Differentiable Immersed Boundaries

[![Warp](https://img.shields.io/badge/Warp-1.21.0.dev0-548000?style=flat-square&logo=nvidia&logoColor=white)](VERSION.md)
[![Python](https://img.shields.io/badge/Python-3.11%2B-326b9b?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Jupyter](https://img.shields.io/badge/Jupyter-5%20recipes-cc5116?style=flat-square&logo=jupyter&logoColor=white)](#gpu-recipes)
[![License](https://img.shields.io/badge/License-Apache%202.0-3768a6?style=flat-square)](LICENSE.md)

[Installation](#build) · [Quickstart](#quickstart) · [Fluid–structure interaction](#fluid-structure-interaction) · [Notebooks](#gpu-recipes) · [Examples](#running-examples) · [API](#api-guide) · [中文研究说明](warp/examples/ibm/README.zh.md)

[![Two immersed hydrofoils with prescribed heave and pitch. Dots mark the moving boundaries. Colors show signed vorticity.](docs/img/ibm_tandem.gif)](warp/examples/ibm/02_tandem.ipynb)

**Tandem hydrofoils** · Re = 200 · 90° phase lag · [Reproduce the animation](warp/examples/ibm/02_tandem.ipynb)

This research build of [NVIDIA Warp](https://github.com/NVIDIA/warp/tree/40a8800023bc5cdd142bbaabe9dec658d2de853c) adds the immersed boundary method (IBM) for 2D flow and fluid–structure interaction. Compose `warp.ibm` kernels with `wp.launch` and differentiate coupled steps with `wp.Tape`.

An immersed boundary represents a solid surface by moving markers on a fixed fluid grid. A marker samples the local fluid velocity. The difference from the wall velocity determines a correction, which is spread back to neighboring faces. In two-way coupling, the opposite impulse and its moment act on the body.

Use the [Warp programming guide](https://nvidia.github.io/warp/) for arrays, kernels and automatic differentiation. The IBM kernels, examples and tests live in this research checkout.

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
python -m unittest warp.tests.test_ibm
```

- **Linux ARM64** · Tested on GB10 with CUDA 13.0. Use this checkout for all five recipes. The [previous wheel](https://github.com/jkrescue/WarpFSI/releases/tag/ibm-2026.12.1) predates the disk example.
- **Linux x86-64** · Build on the target machine using the same commands. Hardware validation is pending.
- **CPU only** · Replace the build command with `uv run build_lib.py --no-cuda` and use `--device cpu` for the simulation scripts.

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

The all-ones seed gives every face equal weight. The interpolation weights sum to one, so the total is `-2 * gain`. This example stops before pressure projection. [Notebook 01](warp/examples/ibm/01_transfer.ipynb) adds a custom wall law inside a Warp kernel and checks its derivative with central differences.

## Fluid-structure interaction

**Can a lateral force and a torque reduce disk vibration?** The disk moves in x and y and rotates against a torsional spring. IBM transfers fluid impulses to all three coordinates. The objective combines lateral displacement, rim travel and actuator effort.

[![Disk motion and the normal and tangential wall directions](docs/img/ibm_disk.png)](warp/examples/ibm/05_damping.ipynb)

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

The 96-step GB10 run gives approximately `3.2637 -> 2.1313`. The input acts on the support. The positions and velocities are solved at every step. [Notebook 05](warp/examples/ibm/05_damping.ipynb) compares zero and finite coupling, checks wall slip and torque, and replays the controls at half the time step.

## GPU recipes

Launch JupyterLab from the checkout. Open any notebook in `warp/examples/ibm/` with the current Python kernel and run all cells. Each starts independently on `cuda:0`.

```bash
uv pip install jupyterlab ipykernel matplotlib
# Tandem hydrofoils only. Use cupy-cuda12x for CUDA 12.
uv pip install cupy-cuda13x
python -m jupyterlab
```

| Notebook | IBM calculation | Check |
|---|---|---|
| [<img src="docs/img/ibm_transfer.png" width="265" alt="Case 01">](warp/examples/ibm/01_transfer.ipynb)<br>[01 · Marker transfer](warp/examples/ibm/01_transfer.ipynb) | Write a wall law inside a Warp kernel | Compare the gain derivative with finite differences |
| [<img src="docs/img/ibm_foils.png" width="265" alt="Case 02">](warp/examples/ibm/02_tandem.ipynb)<br>[02 · Tandem hydrofoils](warp/examples/ibm/02_tandem.ipynb) | Move two immersed surfaces on a fixed mesh | Measure slip on each foil and render vorticity |
| [<img src="docs/img/ibm_inverse.png" width="265" alt="Case 03">](warp/examples/ibm/03_identify.ipynb)<br>[03 · Coupled inversion](warp/examples/ibm/03_identify.ipynb) | Transfer reaction impulses to a spring-mounted body | Recover stiffness, viscosity and inlet speed from synthetic data |
| [<img src="docs/img/ibm_ellipse.png" width="265" alt="Case 04">](warp/examples/ibm/04_shape.ipynb)<br>[04 · Shape optimization](warp/examples/ibm/04_shape.ipynb) | Differentiate marker positions and quadrature weights | Reduce integrated squared displacement at fixed area |
| [<img src="docs/img/ibm_disk.png" width="265" alt="Case 05">](warp/examples/ibm/05_damping.ipynb)<br>[05 · Immersed disk](warp/examples/ibm/05_damping.ipynb) | Compare wall slip and reactions across IBM iterations | Check force and torque gradients, then replay the optimized controls at half the time step |

## Running examples

From the checkout, run any simulation below. The first two commands form a pair. The first writes 72 flow snapshots to a new directory and the second renders the animation. The remaining examples print their numerical results.

```bash
python -m warp.examples.ibm.example_tandem runs/tandem --device cuda:0
python -m warp.examples.ibm.plot_tandem runs/tandem runs/tandem.gif
python -m warp.examples.ibm.example_identify --device cuda:0
python -m warp.examples.ibm.example_shape --device cuda:0
python -m warp.examples.ibm.example_damping --device cuda:0
```

## API guide

| Task | Warp entry points | Convention |
|---|---|---|
| Define a staggered grid | [`make_grid_2d`](warp/_src/ibm/transfer.py) | Face velocities have shape `(2, nx, ny)`. Positions and impulses have shape `(markers, 2)`. |
| Exchange momentum | [`gather_mac2d`, `compute_direct_forcing`, `scatter_add_mac2d`](warp/_src/ibm/transfer.py) | Zero the increment before accumulation. Pair cubic gather with cubic scatter. Keep the full stencil inside x. |
| Advance the fluid | [`predict_velocity`](warp/_src/ibm/flow.py), [`PressureProjector`](warp/_src/ibm/projection.py) | Reuse the projector on one device. The optional FFT backend requires CuPy on CUDA. |
| Couple a support | [`advance_coupled`](warp/_src/ibm/step.py) | One position–rate pair per coordinate. Pass the active tape when differentiating. |
| Recompute long trajectories | [`integrate_checkpointed`](warp/_src/ibm/replay.py) | Return fresh arrays each step and keep forward and backward on the same stream. |

[Public API](warp/ibm.py) · [Numerical tests](warp/tests/test_ibm.py) · [Warp source baseline](https://github.com/NVIDIA/warp/tree/40a8800023bc5cdd142bbaabe9dec658d2de853c)

## Scope

The solver uses FP64 face velocities on a 2D grid with periodic y. Pressure projection defaults to Warp. The tandem case uses CuPy FFTs on CUDA and prescribed foil motion. The coupled examples use lumped structural models. Inversion uses synthetic data. Experimental validation is pending.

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
