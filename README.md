# WarpFSI

WarpFSI solves two-dimensional incompressible flow around a cylinder using NVIDIA Warp and an immersed boundary method. The cylinder can be fixed, follow a prescribed motion, or move transversely on a spring and damper. The solver computes gradients of integrated squared displacement with respect to applied forces or feedback gains.

## Install

Use Python 3.11 or later. Collaborators with access to this private repository can download the wheel from [v0.6.0](https://github.com/jkrescue/WarpFSI/releases/tag/v0.6.0). Run these commands in the download directory on Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --timeout 120 ./warp_fsi-0.6.0-py3-none-any.whl
warp-fsi check
```

For GPU flow, install the extra matching your CUDA runtime and driver. Choose one installation command below. HydroGym is optional.

| Environment | Install from the same wheel |
| --- | --- |
| CUDA 12 | `python -m pip install './warp_fsi-0.6.0-py3-none-any.whl[cu12]'` |
| CUDA 13 | `python -m pip install './warp_fsi-0.6.0-py3-none-any.whl[cu13]'` |
| CUDA 13 with HydroGym | `python -m pip install './warp_fsi-0.6.0-py3-none-any.whl[cu13,hydrogym]'` |

Use `warp-fsi check --device cuda:0` to verify the first visible GPU. The check compares the feedback cost with a reference and its gradient with a finite difference. The first run compiles Warp kernels.

## Run a case

```bash
warp-fsi init feedback case.json
warp-fsi run case.json --output runs/first
warp-fsi run case.json --restart runs/first/state.npz --output runs/second
```

The CLI uses CPU by default. Add `--device cuda:0` to either run. Each run requires a new output directory. A restart continues the physical state for another window. The cost and gradient cover only that window.

| Preset | What to inspect |
| --- | --- |
| `feedback` | 64 steps at gain 3. The first run gives cost 1.912045 and shared derivative −0.005998. |
| `cylinder` | Fixed cylinder at Re 40. Check the final drag coefficient and wake length in `summary.json`. |
| `free` | Spring-mounted cylinder at Re 100. Plot `y` against `time` in `history.csv`. |

Edit the generated JSON to change `solver` settings, `steps`, or `sample_every`. Use one constant `actions` value or a list with one value per step. With `feedback` enabled the action is the gain in `-tanh(gain * velocity)`. Otherwise a coupled cylinder takes transverse force and a prescribed cylinder takes transverse velocity.

Each run saves the input `case.json`, sampled `history.csv`, diagnostics in `summary.json`, and a restartable `state.npz` containing the final velocity field `u`. Gradient runs also save `gradient.npy` in input order. All quantities use lattice units with unit grid spacing and density. Reactions are raw immersed-boundary impulses per unit time.

## Use Python

```python
import numpy as np
from warp_fsi import Case, Solver

case = Case.preset("feedback")
solver = Solver(**case.solver, device="cpu")
state, cost, grad = solver.rollout(
    np.full(case.steps, case.actions), feedback=True,
    gradient=True, checkpoint_interval=8,
)
print(f"cost={cost:.6f}, dcost/dgain={grad.sum():.6f}")
```

Use `Case.load("case.json").run("runs/python")` for the same files as the CLI.
Use `solver.step(force)` for online control and `solver.reset()` before comparing policies from the same initial state. For HydroGym, pass the coupled configuration to `warp_fsi.hydro.make_env(**case.solver, device="cpu")`.

## Validation

Run `warp-fsi benchmark --device cpu` for the periodic cylinder timing test. From a source checkout, install `python -m pip install -e '.[test,hydrogym]'` and run `python -m pytest -q --device cpu`. Add `--long-cases` to compare full fixed and free trajectories with archived results.

Validation covers CPU and NVIDIA GB10. Coarse-grid wake length depends on marker placement. The vibration lock-in range, lift phase, and other GPU models still require independent verification.

[Methods and validation (Chinese)](WarpFSI.md) · [Research examples](examples/) · [Benchmark data](results/)
