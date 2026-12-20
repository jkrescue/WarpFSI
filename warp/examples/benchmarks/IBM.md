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

### Paired speed test

**Baseline** is direct device-side stepping with `PeriodicFlow.step_device()`. **Replay** captures that same step in a CUDA graph. Both use the same FP64 kernels, four corrections, five projections, geometry and fixed wall targets. Both start from rest. This isolates launch overhead. It does not measure the benefit of changing the discretization.

Warm up each path, then alternate which runs first in six pairs. Synchronize the GPU at each timing boundary. Check both face velocity components after every integration against the first direct result within 10⁻⁹ U. Setup, compilation, capture, host transfers and load diagnostics are excluded. Speedup is the ratio of medians. The reference calculation runs outside the timer.

GB10 · Linux ARM64 · CUDA 13 · driver 580.126.09 · shared GPU · 20 Dec 2026. The solver uses [revision e6e886d](https://github.com/jkrescue/WarpFSI/tree/e6e886d5142339bbec63f021f59ee895b27ff954) with the paired timing harness in this checkout. Seconds per complete integration, median [Q1, Q3]. [All 36 measurements](ibm/replay.json). The JSON keys `eager_seconds` and `seconds` hold direct and replay times respectively. Use an idle GPU for release comparisons.

| Grid | Tangential L2 ↓ | Radial RMS / U ↓ | Direct (s) ↓ | Replay (s) ↓ | Speedup ↑ |
|---|---:|---:|---:|---:|---:|
| 192² | 2.905% | 0.1132% | 0.4401 [0.4400, 0.4401] | 0.3718 [0.3718, 0.3719] | 1.18× |
| 384² | 1.315% | 0.0453% | 1.3329 [1.3326, 1.3331] | 1.1758 [1.1757, 1.1762] | 1.13× |
| 768² | 0.616% | 0.0186% | 10.0776 [10.0677, 10.0789] | 9.6237 [9.5811, 9.6465] | 1.05× |

## External baselines

The 19 Dec 2026 study compared three ways of enforcing the same rotating wall. All used Re = 40, the same in-plane geometry and physical endpoint, and four IBM corrections. Each grid covered all six solver orders. Each process ran once before the synchronized warm measurement. These are end-to-end stepping costs for the listed configurations on a shared GB10, including any in-loop diagnostics.

| Implementation | Discretization | Floating-point format |
|---|---|---|
| [Warp-IBM 037f4de](https://github.com/jkrescue/WarpFSI/tree/037f4de94c4934d30fcdd19791b985a50dd169c0) | 2D staggered projection, cubic transfer, per-step host diagnostics | FP64 |
| [VIVSIM fb84b12](https://github.com/haimingz/vivsim/tree/fb84b12f02e18f3b9dfdf738d6a1a318d81539f9) | JAX, 2D D2Q9 lattice Boltzmann, KBC | FP64 state |
| [XLB f81f882](https://github.com/Autodesk/XLB/tree/f81f882dfc3395552308b56508ba8f28e8cd4ab3) | Warp, D3Q27 lattice Boltzmann, 8 physical planes and 4 halo planes on each side | FP32 |

The XLB default IBM settings produced invalid populations at the step-200 check on the smallest grid. All XLB rows use relaxation 0.25 and tolerance 0 with the requested wall speed unchanged. Wall error remained near 25%. Differences in dimension, numerical method, precision and diagnostic overhead preclude an equal-work ranking or an isolated FP32 versus FP64 conclusion.

### Measurements by grid

Gap widths of 32, 64 and 128 cells correspond to 800, 1,600 and 3,200 steps. The table reports seconds per integration. Lower time and errors are better. Higher relative rate is better.

![Warm time and errors by grid](ibm/comparison.png)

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

At each grid the relative rate is the ratio of the VIVSIM median to the candidate median. VIVSIM is the other 2D implementation with FP64 state. This normalization describes the observed rate of completing the specified integration, with no correction for accuracy or 3D work. Q1 and Q3 are the 25th and 75th percentiles of six synchronized warm times, not confidence bounds.

**Time to meet all three error limits ↓** · Lowest measured median among passing grids. A dash means no tested grid passed. The thresholds are exploratory and apply separately to each error.

| Maximum error per metric | Warp-IBM | VIVSIM | XLB |
|---|---:|---:|---:|
| ≤ 5% | 0.6343 s (192²) | 14.4181 s (768²) | — |
| ≤ 2% | 1.7055 s (384²) | — | — |
| ≤ 1% | 11.8915 s (768²) | — | — |

The three limits apply to tangential L2, wall RMS / U and absolute torque bias. No interpolation or retuning was performed. Peak unified memory was not recorded under a common protocol.

Wall RMS combines tangential and normal residuals from 4,096 independent bilinear probes per circle and takes the worse circle. Torque bias is the signed relative difference between a control-volume angular momentum estimate and the radial reference torque. These metrics belong to the archived study. The public annulus command above runs Warp only.

[Summary CSV](ibm/comparison.csv) uses fractions for errors and seconds for times. To redraw the [comparison](ibm/comparison.png), install Matplotlib and run `python warp/examples/benchmarks/ibm/plot.py` from the checkout. The third-party adapters and raw fields are outside this repository. The chart displays absolute torque bias and logarithmic vertical axes. The CSV retains the sign. Regenerating the figure does not run the solvers.

## Additional IBM checks

These GB10 pilot studies use separate runs and revisions. The annulus CSV covers only the annulus. The external adapters and raw pilot fields are not distributed here.

**Startup Couette flow (17 Dec 2026).** Two immersed plates, gap H, periodic square of side 2H, Re = 32, νt/H² = 0.25. The reference is the transient analytic velocity profile. Disabling IBM left all six controls at rest. The near-wall shear estimate uses the three nearest layers. The impulse estimate divides the total reaction by twice the plate length and the time step because both sides are wetted.

| Solver | H in cells | Profile L2 ↓ | Near-wall shear bias (closer to 0) | Impulse shear bias (closer to 0) |
|---|---:|---:|---:|---:|
| Warp-IBM | 32 | 1.031% | +25.676% | +0.425% |
| VIVSIM | 32 | 3.691% | -54.432% | +1.971% |
| Warp-IBM | 64 | 0.495% | +25.297% | +0.209% |
| VIVSIM | 64 | 1.807% | -49.086% | +0.851% |
| Warp-IBM | 128 | 0.241% | +25.137% | +0.103% |
| VIVSIM | 128 | 0.844% | -40.294% | +0.362% |

The regularized wall region affects the nearest velocity samples. Small profile errors alone do not validate local shear. Lattice viscosity also changed with resolution.

| Two-way checks | Warp-IBM | VIVSIM (JAX) | Quantity |
|---|---:|---:|---|
| B02 · Fixed cylinder, Re = 100, 1024² | 1.46772 | 1.43555 | Mean drag coefficient |
| B02 · Fixed cylinder, Re = 100, 1024² | 0.17131 | 0.16755 | Lift Strouhal number |
| B03 · Flapping wing, 768², 32 poses | 2.120 ms | 6.618 ms | Batch time ↓ · transfers only |

**Fixed cylinder (19 Dec 2026).** Re = 100, 32 cells per diameter, 1024² grid. The table uses the last 60 of 360 convective time units. Warp-IBM advanced 57,600 steps and VIVSIM 230,400 with different outlet treatments. Lift half-ranges were 0.35665 and 0.37225, respectively. There was no independent same-domain reference or comparable timing protocol.

**Flapping-wing transfer (17 Dec 2026).** Each FP64 batch clears the grid, samples and spreads 262 markers for each of 32 poses at 128 cells per chord. The reported time is the median of six process medians per implementation, each with three warmups and nine timed batches. Warp used CUDA graphs and reused buffers. VIVSIM used JAX JIT with lax.map, rebuilt stencils and returned fresh arrays. Geometry generation, fluid advancement and host readback were excluded. The 288 MiB dense output per batch is not a peak memory measurement.

## Gradient check

At the original support parameters, compare the gradient of mean (y/D)² over 20 convective units against independent centered differences. The coordinates are log stiffness and log damping. Each perturbation starts from the same initial condition. The diagnostic below uses eight forward solves and one checkpointed reverse-mode evaluation. It checks a discrete derivative, not physical accuracy.

| Parameter | Warp Tape | Difference quotient at h = 0.001 | Relative difference at h = 0.002 | At h = 0.001 |
|---|---:|---:|---:|---:|
| Log stiffness | −2.998758e−5 | −2.998733e−5 | 3.30e−5 | 8.29e−6 |
| Log damping | −2.042949e−6 | −2.042949e−6 | 3.83e−7 | 9.60e−8 |

```python
import numpy as np
import warp as wp
import warp.ibm
from warp.examples.ibm.example_support import N, simulate

with wp.ScopedDevice("cuda:0"):
    plan = wp.ibm.PressureProjector(N, inlet=True, backend="fft")
    objective, gradient = simulate(plan, 20, interval=32)
    for h in (0.002, 0.001):
        fd = []
        for direction in np.eye(2):
            lo, hi = [simulate(plan, 20, sign * h * direction)[0] for sign in (-1, 1)]
            fd.append((hi - lo) / (2 * h))
        print(h, gradient, fd, np.abs((gradient - fd) / fd))
        np.testing.assert_allclose(gradient, fd, rtol=1e-4, atol=0)
```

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
