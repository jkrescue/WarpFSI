# Warp · Immersed boundaries

[![Warp](https://img.shields.io/badge/Warp-1.21.0.dev0-548000?style=flat-square&logo=nvidia&logoColor=white)](VERSION.md)
[![Python](https://img.shields.io/badge/Python-3.11%2B-326b9b?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Jupyter](https://img.shields.io/badge/Jupyter-4%20recipes-cc5116?style=flat-square&logo=jupyter&logoColor=white)](#gpu-recipes)
[![License](https://img.shields.io/badge/License-Apache%202.0-3768a6?style=flat-square)](LICENSE.md)

[Build](#build) · [GPU recipes](#gpu-recipes) · [API](warp/ibm.py) · [Tests](warp/tests/test_ibm.py) · [中文研究说明](warp/examples/ibm/README.zh.md)

[![Two immersed hydrofoils with prescribed heave and pitch. Dots mark the moving boundaries. Colors show signed vorticity.](docs/img/ibm_tandem.gif)](warp/examples/ibm/02_tandem.ipynb)

**Tandem hydrofoils** · Re = 200 · 90° phase lag · [Reproduce the animation](warp/examples/ibm/02_tandem.ipynb)

This research version of [NVIDIA Warp](https://github.com/NVIDIA/warp/tree/40a8800023bc5cdd142bbaabe9dec658d2de853c) adds `warp.ibm` for two-dimensional immersed boundaries and differentiable fluid–structure interaction. Use Warp arrays, launch kernels on your own stream and differentiate through the coupled motion with `wp.Tape`.

## Build

Build this checkout in a fresh environment. It installs as `warp-lang` and shares the `warp` import with upstream releases. The standard PyPI distribution does not include this research module.

For Linux, install Git, [uv](https://docs.astral.sh/uv/), a C++ compiler, an NVIDIA GPU driver and the CUDA Toolkit. Make `nvcc` available on your path. The build downloads compiler dependencies.

```bash
git clone https://github.com/jkrescue/WarpFSI.git
cd WarpFSI
uv venv --python 3.12
source .venv/bin/activate
uv run build_lib.py
uv pip install -e .
python -c 'import warp as wp, warp.ibm; print(wp.get_device("cuda:0").name, wp.ibm.__name__)'
```

For a local Linux wheel, run `uv build --wheel -C--build-option=--manylinux=linux` after compiling. Build on the target architecture with a compatible system toolchain. The [research release](https://github.com/jkrescue/WarpFSI/releases/tag/ibm-2026.12.1) lists the tested environment.

## First boundary correction

Sample a unit flow at a stationary marker, compute the impulse and spread it back to the staggered grid. With a gain of 0.5 the two components sum to −1. This is one correction before pressure projection.

```python
import warp as wp
import warp.ibm

with wp.ScopedDevice("cuda:0"):
    grid = wp.ibm.make_grid_2d()
    u = wp.ones((2, 8, 8), dtype=wp.float64)
    x = wp.array([[3.25, 4.75]], dtype=wp.float64)
    v, wall = wp.empty_like(x), wp.zeros_like(x)
    gain = wp.array([0.5], dtype=wp.float64)
    impulse, delta = wp.empty_like(x), wp.zeros_like(u)
    valid = wp.empty(x.shape, dtype=wp.int32)
    wp.launch(wp.ibm.gather_mac2d, x.shape, inputs=[u, x, grid], outputs=[v])
    wp.launch(wp.ibm.compute_direct_forcing, x.shape, inputs=[v, wall, gain], outputs=[impulse])
    wp.launch(wp.ibm.scatter_add_mac2d, x.shape, inputs=[x, impulse, grid], outputs=[delta, valid])
    print(valid.numpy(), delta.numpy().sum())
```

## GPU recipes

Run JupyterLab from the checkout. Choose the environment above and run the cells in order. All notebooks start on `cuda:0`. The default pressure solver uses Warp alone. The larger hydrofoil case selects `backend="fft"` and uses CuPy on CUDA. For CUDA 12, replace `cupy-cuda13x` with `cupy-cuda12x`.

```bash
uv pip install jupyterlab ipykernel matplotlib cupy-cuda13x
python -m jupyterlab
```

| Notebook | IBM calculation | Check |
|---|---|---|
| [01 · Marker transfer](warp/examples/ibm/01_transfer.ipynb) | Write a wall law inside a Warp kernel | Compare the gain derivative with finite differences |
| [02 · Tandem hydrofoils](warp/examples/ibm/02_tandem.ipynb) | Move two immersed surfaces on a fixed mesh | Measure slip on each foil and render vorticity |
| [03 · Coupled inversion](warp/examples/ibm/03_identify.ipynb) | Transfer reaction impulses to a spring-mounted body | Recover stiffness, viscosity and inlet speed from synthetic data |
| [04 · Shape optimization](warp/examples/ibm/04_shape.ipynb) | Differentiate marker positions and quadrature weights | Reduce integrated displacement at fixed area |

For batch runs, use the same implementations from the command line. Choose fresh output paths for the hydrofoil snapshots and animation.

```bash
python -m warp.examples.ibm.example_tandem runs/tandem --device cuda:0
python -m warp.examples.ibm.plot_tandem runs/tandem runs/tandem.gif
python -m warp.examples.ibm.example_identify --device cuda:0
python -m warp.examples.ibm.example_shape --device cuda:0
python -m warp.tests -s default -k TestIBM
```

## Scope

IBM uses FP64 face velocities on a 2D staggered grid with periodic y. The coupled examples use lumped structural coordinates. Hydrofoil motion is prescribed. The optimization examples exercise numerical models with synthetic data. They have no experimental validation.

The research changes live in [warp.ibm](warp/ibm.py), [its implementation](warp/_src/ibm), [examples](warp/examples/ibm), tests and documentation. The upstream version string is preserved. Record the Git commit alongside results.

## License

Warp is provided under the Apache License, Version 2.0.
Please see [LICENSE.md](https://github.com/NVIDIA/warp/blob/main/LICENSE.md) for full license text.

This project will download and install additional third-party open source software projects.
Review the license terms of these open source projects before use.

### Building from Source

When building Warp from source using the `build_lib.py` script, the build process automatically
downloads [NVIDIA libmathdx](https://developer.nvidia.com/cublasdx-downloads). Pre-built Warp
packages (e.g., from PyPI) already include libmathdx statically linked into the library binaries.
In both cases, libmathdx is governed by the
[NVIDIA Software License Agreement](https://github.com/NVIDIA/warp/blob/main/licenses/libmathdx-LICENSE.txt).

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
[NVIDIA Software License Agreement and CUDA Supplement](https://github.com/NVIDIA/warp/blob/main/licenses/cuda-LICENSE.txt).

Licenses for other third-party code included in Warp are in the
[licenses](https://github.com/NVIDIA/warp/tree/main/licenses) directory.

### Optional cuTile Dependencies

The experimental cuTile interoperability module (`warp.experimental.cutile`) relies on optional
dependencies that are not bundled in Warp's wheels or source distribution. Users install them
explicitly through pip, either individually or through the `warp-lang[cutile]` extra. Pip handles
the installation; Warp uses the installed packages and tools without downloading or installing
them itself.

The cuTile packages themselves, [cuda-tile](https://pypi.org/project/cuda-tile/) and
[cuda-tile-preview](https://pypi.org/project/cuda-tile-preview/), are open source (Apache-2.0).
They depend on the following NVIDIA proprietary CUDA Toolkit components, which are governed by the
[NVIDIA Software License Agreement and CUDA Supplement](https://github.com/NVIDIA/warp/blob/main/licenses/cuda-LICENSE.txt):

- [nvidia-cuda-crt](https://pypi.org/project/nvidia-cuda-crt/)
- [nvidia-cuda-nvcc](https://pypi.org/project/nvidia-cuda-nvcc/)
- [nvidia-cuda-runtime](https://pypi.org/project/nvidia-cuda-runtime/)
- [nvidia-cuda-tileiras](https://pypi.org/project/nvidia-cuda-tileiras/)
- [nvidia-nvjitlink](https://pypi.org/project/nvidia-nvjitlink/)
- [nvidia-nvvm](https://pypi.org/project/nvidia-nvvm/)
