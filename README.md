# WarpFSI

WarpFSI is a differentiable 2D fluid–structure interaction solver built with NVIDIA Warp.
It uses an immersed boundary method to couple incompressible flow to a cylinder
that can be fixed, follow prescribed motion, or oscillate transversely on a spring and damper.

Use the same `Solver` on CPU or CUDA to simulate motion, compute control gradients,
and replay feedback policies through HydroGym.

## Install

Use Python 3.11 or later in a virtual environment. From the repository root,
choose one command for your runtime.

| Runtime | Command |
| --- | --- |
| CPU | `python -m pip install -e '.[test,hydrogym]'` |
| CUDA 12 | `python -m pip install -e '.[cu12,test,hydrogym]'` |
| CUDA 13 | `python -m pip install -e '.[cu13,test,hydrogym]'` |

## Differentiate a feedback controller

This example applies a bounded force `-tanh(gain * velocity)` for 64 steps.
The cost is the time integral of squared transverse displacement.
Summing the per-step gradients gives the derivative with respect to one shared gain.

```python
import numpy as np
from warp_fsi import Solver

solver = Solver(
    device="cpu", mode="coupled", inlet=True, n=48, diameter=8,
    reynolds=40, dt=0.5, stiffness=0.2, damping=0.05, initial=(0.25, 0.01),
)
state, cost, grad = solver.rollout(
    np.full(64, 3.0), feedback=True, gradient=True, checkpoint_interval=8,
)
print(f"cost={cost:.6f}, dcost/dgain={grad.sum():.6f}")
```

Expected output is `cost=1.912045, dcost/dgain=-0.005998`.
Use `device="cuda:0"` for the first visible GPU. Each rollout advances the solver.
Call `solver.reset()` before comparing gains from the same initial state.

## Verify results

```bash
python -m pytest -q --device cpu
python examples/feedback.py --device cpu
python examples/review.py --discretization
```

The feedback example checks the gradient against a HydroGym finite difference.
The review command summarizes archived cylinder simulations. For timing and memory
measurements, run `python examples/compare.py --device cuda:0`.

## Validation scope

Tests cover 2D flow, a single transverse degree of freedom, and control gradients
on CPU and NVIDIA GB10. Wake length is sensitive to marker placement on coarse
grids. The vortex-induced vibration lock-in range and lift phase still need
independent validation.

[Methods and validation report (Chinese)](WarpFSI.md) · [Examples](examples/) · [Benchmark data](results/)
