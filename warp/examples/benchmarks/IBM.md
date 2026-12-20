# Immersed boundary benchmarks

[Build and GPU dependencies](../../../README.md#build) · [Annulus implementation](benchmark_ibm.py) · [Support design](../ibm/example_support.py) · [Notebook 14](../../../recipes/14_cylinder_support_design_and_validation.ipynb)

Run from a built checkout with the matching CUDA version of CuPy. Record the revision and GPU for every run.

```bash
git rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version --format=csv
python -m warp.examples.benchmarks.benchmark_ibm --gap 32 64 128
```

## Rotating annulus

Two concentric immersed circles of radii H and 2H enclose initially stationary fluid. The inner wall starts rotating at speed U = 0.04. The outer wall remains fixed. The square periodic grid spans 6H. Set UH/ν = 40 and stop at νt/H² = 0.025. Each step uses four marker corrections and five pressure projections in FP64.

The reference integrates the axisymmetric diffusion equation for tangential speed with 512 radial intervals, including the curvature term −v/r². The relative L2 norm uses **tangential velocity** at all cell centers strictly between the walls. The radial RMS is normalized by U. Neither measures wall slip or torque.

Each grid starts with an uncaptured integration. Six synchronized CUDA graph replays start from rest and check both velocity components against that integration. The tolerance is 10⁻⁹ U per face. JSON output includes all six times and the 25th, 50th and 75th percentiles in seconds. Timing excludes setup, compilation, graph capture, host readback and load diagnostics. The geometry and targets remain fixed. Use the mixer example for time-dependent wall motion.

GB10 (Linux ARM64, CUDA 13, shared GPU), 2026-12-20. Times are local observations. Use an idle GPU when comparing revisions.

| H | Grid | Steps | Tangential L2 error | Radial RMS / U | Median s [Q1, Q3] |
|---:|---:|---:|---:|---:|---:|
| 32 | 192² | 800 | 2.905% | 0.1132% | 0.3750 [0.3750, 0.3751] |
| 64 | 384² | 1600 | 1.315% | 0.0453% | 1.1520 [1.1516, 1.1522] |
| 128 | 768² | 3200 | 0.616% | 0.0186% | 9.6052 [9.6048, 9.6063] |

## Spring-mounted cylinder

```bash
# Optimize the first 80 convective units only
python -m warp.examples.ibm.example_support
# Or optimize and compute all three long trajectories in a new directory
python -m warp.examples.ibm.example_support --validate runs/support
```

The second command includes optimization. Use a fresh output path. Each NPZ contains the stiffness and damping ratios and 115,200 history rows. Columns are tU/D, y/D, transverse speed divided by U, lift coefficient inferred from support motion, and marker slip RMS divided by U. Recheck without repeating the simulation with the following command.

```python
from pathlib import Path
import numpy as np
from warp.examples.ibm.example_support import assess

for path in sorted(Path("runs/support").glob("*.npz")):
    with np.load(path) as run:
        print(path.stem, assess(run["history"], run["ratios"]))
```

At Re = 100, a 512² grid spans 16D. The cylinder center starts at (4D, 8D). The initial reduced velocity is 6, the mass parameter is 10 times displaced fluid mass, and the initial damping ratio is 0.01. The streamwise inlet and outlet use the mixed pressure projection. The transverse direction is periodic. The body translates in one direction. Eight weighted corrections use the same gain schedule for every design.

The objective J is the mean of (y/D)². Projected gradient descent varies log stiffness and log damping within ±10% bounds on the physical coefficients. Reverse mode uses 32-step checkpoints. The objective covers (0, 80] only. The later interval continues the same trajectory. It tests the time horizon at one inflow condition.

| Stiffness ratio | Damping ratio | J (0, 80] | J (80, 720] | Final A/D | Period CV in the two windows | Screen |
|---:|---:|---:|---:|---:|---|---|
| 1.00 | 1.00 | 0.008890 | 0.055587 | 0.33946 | both below 0.001% | Pass |
| 0.90 | 1.10 | 0.001903 | 0.003028 | 0.11367 | 8.89%, 8.04% | Fail |
| 0.95 | 1.10 | 0.005038 | 0.039360 | 0.29394 | both below 0.001% | Pass |

![GB10 transverse displacement in the two late windows](../../../recipes/assets/support_response.png)

Amplitude is half the displacement range. Periods use upward crossings of the window mean. Windows (600, 660] and (660, 720] each require eight complete cycles and period coefficient of variation below 2%. Amplitude and frequency changes must stay below 2% and 1% respectively.

The optimizer reached both bounds. Feasible one-sided differences at a log step of 10⁻⁶ agreed with the stiffness and damping derivatives to relative differences of 1.86×10⁻⁵ and 3.51×10⁻⁷ in the original GB10 run. The lowest objective did **not** pass the period screen. The intermediate stiffness was tested after observing that failure. Its later mean square fell by 29.2% and its final amplitude by 13.4% relative to the baseline. This single-grid study does not establish a stable operating range, a global optimum or experimental accuracy.
