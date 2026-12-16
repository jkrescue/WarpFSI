<h1 align="center">WarpFSI</h1>

<p align="center"><strong>Differentiable flow, immersed boundaries and structural dynamics in NVIDIA Warp</strong></p>

<p align="center">
  <a href="https://github.com/jkrescue/WarpFSI/releases/latest"><img alt="Release 0.14.0" src="https://img.shields.io/badge/release-v0.14.0-3768a6?style=flat-square"></a>
  <a href="pyproject.toml"><img alt="Python 3.11 or newer" src="https://img.shields.io/badge/Python-3.11%2B-326b9b?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="https://github.com/NVIDIA/warp"><img alt="NVIDIA Warp 1.14 to below 2" src="https://img.shields.io/badge/Warp-1.14%20to%20%3C2-548000?style=flat-square&amp;logo=nvidia&amp;logoColor=white"></a>
  <a href="#recipes"><img alt="Jupyter recipes" src="https://img.shields.io/badge/Jupyter-9%20recipes-cc5116?style=flat-square&amp;logo=jupyter&amp;logoColor=white"></a>
  <a href="#installation"><img alt="CUDA 12 or 13" src="https://img.shields.io/badge/CUDA-12%20%7C%2013-416a35?style=flat-square"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="examples/README.md">Recipes</a> ·
  <a href="#native-warp">API</a> ·
  <a href="WarpFSI.md">中文技术文档</a> ·
  <a href="#license">License</a>
</p>

[![Two pitching and heaving hydrofoils with immersed boundary markers, instantaneous streamlines and signed vorticity](results/validation/tandem.gif)](examples/notebooks/09_tandem.ipynb)

<p align="center">Tandem hydrofoils · Re = 200 · Prescribed motion · <a href="examples/notebooks/09_tandem.ipynb">Run the IBM notebook</a> · <a href="examples/README.md#tandem-hydrofoils">Reproduce the animation</a></p>

WarpFSI solves two-dimensional incompressible flow on a staggered grid and couples it to moving bodies with the immersed boundary method (IBM). Use the flow and structural kernels independently, or differentiate a coupled trajectory with `wp.Tape`. You own the arrays, time loop and objective.

## Installation

Use Python 3.11+ and an NVIDIA GPU. From an activated virtual environment, choose the extra matching your CUDA runtime. The commands below use CUDA 13. For CUDA 12, replace `cu13` with `cu12`.

```bash
git clone https://github.com/jkrescue/WarpFSI.git
cd WarpFSI
python -m pip install -e '.[cu13,notebook]'
warp-fsi check --device cuda:0
```

For an installation without the examples, download the [wheel and checksum](https://github.com/jkrescue/WarpFSI/releases/tag/v0.14.0) and run `python -m pip install './warp_fsi-0.14.0-py3-none-any.whl[cu13]'`.

**GPU selection.** The CLI, examples, `Solver` and `Case.run` default to `cuda:0`, the first visible GPU. Use `--device cuda:1` to select another GPU or `--device cpu` for an explicit CPU run. The CLI uses CuPy for CUDA pressure projection. Native programs can use `flow.Projector(..., backend="warp")` without CuPy.

## Quick start

Run a spinning, spring-mounted disk for 600 steps. Use a fresh filename and output directory.

```bash
warp-fsi init spin spin.json
warp-fsi run spin.json --device cuda:0 --output runs/spin
```

Check `runs/spin/summary.json` for the device, final state and wall slip. The final angular speed should be about **0.000619**. [Inspect the history and restart the simulation](examples/README.md#rotating-disk).

## Recipes

From the repository root, start JupyterLab with `python -m jupyterlab`. Open a notebook under `examples/notebooks` and select **Run → Run All Cells**. Each notebook checks CUDA availability and tests its results. Use the [command-line guide](examples/README.md) for batch runs.

| Task and CLI steps | Notebook | What you will measure |
|---|---|---|
| [🌀 Simulate a cylinder wake](examples/README.md#cylinder-wake) | [Open 01](examples/notebooks/01_wake.ipynb) | Plot the wake and check transverse displacement |
| [⚙️ Restart a rotating disk](examples/README.md#rotating-disk) | [Open 02](examples/notebooks/02_spin.ipynb) | Check angular velocity, torque and restart continuity |
| [🔬 Assemble an IBM correction](examples/README.md#native-ibm) | [Open 03](examples/notebooks/03_ibm.ipynb) | Differentiate a boundary impulse with native Warp operators |
| [📐 Estimate fluid viscosity](examples/README.md#analytical-data) | [Open 04](examples/notebooks/04_viscosity.ipynb) | Fit the decay of a shear wave |
| [📐 Estimate spring stiffness](examples/README.md#analytical-data) | [Open 05](examples/notebooks/05_stiffness.ipynb) | Compare analytical and discrete oscillator responses |
| [🎯 Identify three coupled parameters](examples/README.md#joint-inversion) | [Open 06](examples/notebooks/06_inlet.ipynb) | Recover stiffness, viscosity and inlet speed from synthetic observations |
| [📉 Optimize geometry and stiffness](examples/README.md#shape-design) | [Open 07](examples/notebooks/07_shape.ipynb) | Preserve area and compare designs on three grids |
| [⏱️ Profile long trajectories](examples/README.md#checkpointing) | [Open 08](examples/notebooks/08_checkpointing.ipynb) | Compare full and checkpointed derivatives, time and memory |
| [🌊 Simulate tandem hydrofoils](examples/README.md#tandem-hydrofoils) | [Open 09](examples/notebooks/09_tandem.ipynb) | Track moving IBM markers and visualize wake interactions |

## Native Warp

```python
import warp as wp
from warp_fsi import structure

with wp.ScopedDevice("cuda:0"):
    q = wp.array([[1.0, 0.0]], dtype=wp.vec2d)
    load = wp.zeros((1, 1), dtype=wp.float64)
    params = wp.array([2.0, 0.1, 0.7], dtype=wp.float64, requires_grad=True)
    out = wp.empty_like(q, requires_grad=True)
    loss = wp.zeros(1, dtype=wp.float64, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(structure.advance_material, 1,
                  inputs=[q, load, 0, params, 0.5], outputs=[out])
        wp.launch(structure.displacement_cost, 1, inputs=[out, 0.5], outputs=[loss])
    tape.backward(loss=loss)
    print(params.grad.numpy())  # mass, damping, stiffness
```

| Component | Entry points |
|---|---|
| [Flow](src/warp_fsi/flow.py) | `predict_viscosity`, `predict_inlet`, `Projector` |
| [Immersed boundaries](src/warp_fsi/ibm.py) | `ellipse_markers`, `gather_mac2d`, `direct_forcing`, `scatter_add_mac2d` |
| [Structure](src/warp_fsi/structure.py) | `advance_material`, `react_material`, `coupling_gain` |
| [Coupled step](src/warp_fsi/_step.py) and [reverse mode](src/warp_fsi/_replay.py) | `coupled_step`, `checkpointed` |

## Validation

```bash
python -m pip install -e '.[cu13,plot,test]'
python -m pytest -q --device cuda:0
python -m examples.validate --level 1 --device cuda:0
```

Add `--long-cases` to pytest for trajectory regressions. The optional `hydrogym` extra enables control tests and validation levels 5 and 9. See [benchmark results](results/benchmarks.json), [gradient and design results](results/adjoint.json) and [methods and limitations](WarpFSI.md).

Validation covers CPU and NVIDIA GB10. Structures use lumped parameters. The coupled examples support translation of disks and axis-aligned ellipses, with rotation limited to disks. The design studies use numerical observations and simulations. Independent experimental validation of shape improvements is still open.

## License

This public repository has no project license. Contact the [maintainer](https://github.com/jkrescue) for permission to reuse or redistribute the code. [NVIDIA Warp](https://github.com/NVIDIA/warp) and other dependencies have their own licenses.
