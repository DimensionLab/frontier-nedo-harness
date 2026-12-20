# Verification package

This file is the verification package of the harness solver, case by case. It covers the
model lineage, the solver settings, accuracy and residuals against the float64 rod Newton
reference, uncertainty bounds, where the solver falls back, and one external reference per
scenario.

Command:

```bash
frontier-harness package --checkpoint best.pt --out package/          # all cases
frontier-harness package --checkpoint best.pt --case door-hinge-sweep  # one case
```

The command writes, per case:

- `<case>/verify.json`: every number below.
- `<case>/rollout.pvd`: the learned rollout as a `.vtp` series for ParaView. The point field
  `error_to_reference_mm` is each vertex's distance to the Newton step from the same state.
  Field data per step: `verify/error_mm`, `verify/bound_mm`, `verify/fell_back`,
  `verify/residual_n`.
- `<case>/heavy_cantilever.vtp`, `<case>/catenary.vtp`: the external reference curves, with
  point field `curve` (0 analytic, 1 Newton, 2 learned, 3 learned with fallback, 4 Newton with
  the physical axial stiffness).
- `predictions/<case>.zarr.tar` and `<case>.scene.json`: the Frontier rollout store that the
  run page shows (3D viewer, timeline, signals; `error_to_reference_mm` as a field). This
  needs `frontier_train`.

Machine: Apple M1 Max, CPU, one thread per process, six cases in parallel, with a system
load average near 150 from other work. Compare times within one case only. Source:
`main` at e9895723. It has a newer `frontier-nedo` (rod Newton, contact) than the PR #151
run, so these numbers replace that run's accuracy table.

## Model lineage

| | |
|---|---|
| Checkpoint | `best.pt` of training run `ls-harness-v1f` (PR #142), sha256 `72a42a1ab332f2b01eda20de2617f962b9a5b50716d31cd47d79d757961c38d1` |
| Model | NeDO learned optimizer, width 96, depth 1, history 1; 113,380 parameters |
| Training | 40,000 steps planned, best checkpoint at step 35,000; one RTX 3090 (CUDA), frontier-train 0.9.6; Frontier run `01a281dc-7360-735c-9189-479478fa27a3` |
| Training scenarios (weight) | `harness_route` (2.0), `harness_route` quasi-static, dt 0.05 (1.0), `harness_door` (1.5), `harness_seat` (1.5), `hose_engine` (1.0), `harness_insertion` (1.0), `nedo/cable_hang` (0.5); parameters drawn from each scenario's ranges |
| Training config | `configs/harness.yaml` (same physics as `docs/research/2026-12-17-learned-solvers/harness/configs/gpu-v1.yaml`) |
| Training eval | `eval/residual_ratio` 0.062 at step 34,999 |

The card has no commit hash (`git_sha` empty). The archive with the checkpoint, log and
metrics is in the training run on the Frontier server.

## Solver settings

All cases: L-BFGS fallback (`frontier.solvers.Fallback`) when the learned updates leave
more than 25 % of the start residual. The holds tolerance is 1 mm. The reference is the rod
Newton method in float64 (`frontier_nedo.rod_newton` through `Problem.converge`) to a
gradient norm of 1e-6 N. It reached 1e-6 N in the route, door and seat cases. In the hose and
insertion cases it stalled at up to 2e-5 N (largest residual over the steps).

| Case | Scenario | dt (s) | Steps | Iterations per step | Mode |
|---|---|---|---|---|---|
| route-dynamic | `harness/harness_route` | 1/120 | 120 | 10 | dynamic |
| route-quasi-static | `harness/harness_route` | 0.05 | 60 | 20 | quasi-static load steps |
| door-hinge-sweep | `harness/harness_door` | 1/120 | 240 | 10 | dynamic, door opens 1.2 rad and closes in 2 s |
| seat-track-slide | `harness/harness_seat` | 1/120 | 240 | 10 | dynamic, seat slides ±0.12 m in 2 s |
| hose-engine-roll | `harness/hose_engine` | 1/120 | 180 | 10 | dynamic, engine rolls 0.1 rad in 1.5 s |
| connector-insertion | `harness/harness_insertion` | 1/120 | 240 | 10 | dynamic, connector pushed through a slot in 2 s |

The case parameters are in `configs/harness.yaml`.

## Accuracy against the Newton reference

At every step of the learned rollout, the same state is also solved by Newton and by L-BFGS
with the same iterations. Error is the largest vertex distance to the Newton step (mm).
Residual ratio is the gradient norm after the step over the norm before it.

| Case | Learned error p50 / p90 / max | L-BFGS p50 / p90 / max | Residual ratio learned / L-BFGS (p50) | Within 1 mm | Fallback | ms per step learned / L-BFGS / Newton |
|---|---|---|---|---|---|---|
| route-dynamic | 1.54 / 2.99 / 7.86 | 2.02 / 5.33 / 6.76 | 0.138 / 0.301 | 2.5 % | 5.0 % | 564 / 477 / 2395 |
| route-quasi-static | 15.3 / 19.9 / 26.0 | 11.1 / 15.1 / 20.3 | 0.003 / 0.104 | 0 % | 0 % | 922 / 818 / 3897 |
| door-hinge-sweep | 1.42 / 2.82 / 7.36 | 1.93 / 3.24 / 9.14 | 0.047 / 0.099 | 36 % | 0.4 % | 381 / 357 / 907 |
| seat-track-slide | 1.00 / 1.71 / 4.07 | 1.42 / 2.67 / 6.59 | 0.092 / 0.330 | 50 % | 10.8 % | 368 / 311 / 2021 |
| hose-engine-roll | 0.40 / 0.81 / 1.73 | 0.93 / 1.25 / 2.31 | 0.046 / 0.105 | 95 % | 5.0 % | 244 / 249 / 1325 |
| connector-insertion | 0.36 / 2.51 / 12.0 | 0.82 / 2.62 / 7.45 | 0.044 / 0.144 | 66 % | 29.2 % | 503 / 272 / 733 |

No learned rollout diverged.

- **Five dynamic cases:** the learned solver is closer to the reference than L-BFGS at the
  same iterations at p50 and p90.
- **Largest errors:** the single largest error is higher than L-BFGS in route-dynamic and
  connector-insertion.
- **route-quasi-static fails:** the error is 15 to 26 mm, worse than L-BFGS. The learned
  residual ratio is 0.003, so a residual check does not detect it (see the uncertainty and
  fallback sections).

## Uncertainty bounds

The bounds use split conformal prediction with miscoverage 0.1.

- **Calibration:** four trajectories of the same scenario with other parameter draws (seeds
  101 to 104). The simulation mode and step count are kept and everything else is drawn
  again. The calibration set uses every second step and never the evaluation case.
- **Two scores:**
  - the error itself, giving a constant bound in mm;
  - the error over the residual after the step (m per N), giving a bound that scales with
    the residual. The residual is known at run time.
- **Coverage:** the share of the evaluation case's steps whose error is within the bound.
  The target is 90 %.

| Case | Calibration steps | Constant bound (mm) | Coverage | Residual-scaled bound p50 / p90 (mm) | Coverage |
|---|---|---|---|---|---|
| route-dynamic | 240 | 4.49 | 96 % | 8.2 / 12.0 | 100 % |
| route-quasi-static | 120 | 38.9 | 100 % | 20.3 / 31.6 | 85 % |
| door-hinge-sweep | 480 | 2.85 | 90 % | 3.0 / 6.1 | 98 % |
| seat-track-slide | 480 | 1.95 | 93 % | 2.9 / 8.7 | 91 % |
| hose-engine-roll | 360 | 1.24 | 99 % | 2.2 / 7.7 | 100 % |
| connector-insertion | 480 | 1.94 | 84 % | 1.2 / 8.6 | 98 % |

- **Constant bound:** covers at least 90 % in five of six cases. connector-insertion has
  84 %: its evaluation case pushes the connector through the slot harder than most
  calibration draws.
- **Residual-scaled bound:** covers 91 to 100 % in the dynamic cases. It is tighter in quiet
  steps and wider when the residual is high. In the quasi-static case it covers only 85 %:
  the error there does not follow the residual.
- **Correlation caveat:** steps within one trajectory are correlated, so the guarantee holds
  only approximately. Coverage was checked on one trajectory per case. Use the bounds for
  these scenarios and parameter ranges only. A new layout, for example from a routing file,
  needs its own calibration draws.

## Where it falls back

| Case | Fallback steps | When | State |
|---|---|---|---|
| route-dynamic | 6 of 120, single steps | t = 0.03 to 0.2 s (4 steps, the initial bulge settling), 0.35 s, 0.75 s | 10 % of steps out of contact, 1 % in contact |
| route-quasi-static | 0 of 60 | none | the residual ratio stays below 0.043; the fallback does not see the 15 to 26 mm error |
| door-hinge-sweep | 1 of 240 | t = 0.83 s, door near fully open (cycle phase 0.42) | in contact with the pillar |
| seat-track-slide | 26 of 240, in 20 runs of 1 to 3 steps | t = 0.2 to 1.52 s (cycle phase 0.1 to 0.76: while the seat moves) | 25 % of steps out of contact, 6 % in contact; 12 % within 5 mm of the seat |
| hose-engine-roll | 9 of 180, longest run 5 steps | t = 0.03 to 0.43 s (first quarter of the roll) | all in contact: 10 % of the contact steps |
| connector-insertion | 70 of 240, last run 53 steps | t = 1.35 s to the end at 2.0 s: the connector enters the slot and seats | 86 % of the contact steps, 2 % of the others |

Fallback steps start from larger residuals: the median start residual is 115 N against
24 N in connector-insertion, and 157 N against 132 N in hose-engine-roll. The fallback
works as a contact handler in the insertion and hose cases. It is blind to the quasi-static
failure.

## External references

The rod model and the Newton reference are compared with two solutions that use none of
this package's code (`references.py`). Each scenario uses its own trunk section and vertex
spacing, read back from the built problem.

- **Heavy elastica:** a cantilever bent by its own weight, with `w L^3 / EI = 6` (large
  deflection). The exact inextensible solution comes from shooting with RK4, and its
  small-load limit matches `w L^4 / 8 EI` to 1e-4 (test). The rod is clamped by a connector
  (two pinned vertices), so the analytic beam starts at their midpoint.
- **Catenary:** 2.0 m of cable pinned without moment at the ends of a 1.8 m span. The rod
  keeps its bending stiffness, so the shape departs from the catenary over about one bending
  length `sqrt(EI / H)` at each pin.

Error is the largest vertex distance to the analytic curve at the same arc length, in mm.
The percentage is relative to the analytic deflection.

| Scenario section | Heavy elastica: deflection, Newton error | Learned, 200 quasi-static steps | Catenary: Newton error (stretch) | Newton with physical EA | Learned, 200 quasi-static steps |
|---|---|---|---|---|---|
| route, 12 mm bundle, EI 2.0e-3 N m², 15 mm spacing | 82.3 mm, 0.74 mm (0.9 %) | 25.3 mm (31 %), not settled | 8.3 mm, 2.2 % (0.35 %) | 0.20 mm (0.05 %) | 185 mm (49 %), stretch 4.5 % |
| door, 12 mm bundle, 12 mm spacing | 84.4 mm, 0.49 mm (0.6 %) | 36.8 mm (44 %), not settled | 5.3 mm, 1.4 % (0.22 %) | 0.20 mm (0.05 %) | 266 mm (70 %) |
| seat, 9 mm bundle, EI 6.4e-4, 15 mm spacing | 66.3 mm, 0.85 mm (1.3 %) | 21.9 mm (33 %), not settled | 14.7 mm, 3.8 % (0.63 %) | 0.12 mm (0.03 %) | 173 mm (45 %) |
| hose, 32 × 4 mm, EI 0.28, 19 mm spacing | 304 mm, 0.38 mm (0.12 %) | 342 mm (113 %), not settled | 10.9 mm, 2.9 % (0.37 %) | 10.9 mm (same: the hose EA is the physical one) | 327 mm (86 %) |
| insertion, 10 mm bundle, EI 9.8e-4, 15 mm spacing | 72.1 mm, 0.77 mm (1.1 %) | 5.7 mm (7.8 %), not settled | 11.5 mm, 3.0 % (0.49 %) | 0.15 mm (0.04 %) | 179 mm (47 %) |

What this shows:

- **Newton matches the elastica.** The rod model with the Newton reference is within 0.1 to
  1.3 % of the exact heavy elastica, and the error grows with vertex spacing over cantilever
  length. Bending and gravity are right at the spacings the scenarios use.
- **Catenary error comes from stretch.** The 1.4 to 3.8 % catenary error of the bundles comes
  from axial stretch: the solve uses an axial stiffness of 100 EI/l² (README, Limits), and the
  bundles stretch 0.2 to 0.6 % under the chain tension. With the physical EA they meet the
  catenary within 0.05 %. A thin 5 mm bundle stretches several per cent (test). Route
  geometry under tension therefore sags slightly more than the real bundle. The hose error
  (2.9 %) is its bending length (0.17 m), which is physical.
- **The learned solver does not reach static equilibrium.** On the static references it
  still moves 2 to 7 mm per step after 200 steps, stretches the cable by up to 15 %, and ends
  8 to 113 % away from the analytic shape. The fallback does not change this, because the
  residual ratio stays below its threshold. This matches the quasi-static case above. Use
  the learned solver for dynamic steps inside the trained scenarios, and use Newton for
  static routing and equilibrium shapes.

## Earlier results (PR #151 run, older `frontier-nedo`)

The sections below come from the PR #151 run on the earlier `frontier-nedo` (Newton,
contact) and were not re-run here. They still describe the same checkpoint.

### Engineering outputs: learned rollout against converged rollout

Same start, same steps; the converged rollout solves each step with Newton. Extremes over the
run.

| Case | Output | Learned | Converged |
|---|---|---|---|
| route-dynamic | min bend radius ratio | 0.36 | 0.86 |
| | steps below allowed bend radius | 54 | 6 |
| | max clip load (N) | 50.0 | 3.6 |
| | min clearance (mm) | −0.49 | −0.05 |
| | final length (m) / min span slack | 1.648 / 1.030 | 1.649 / 1.034 |
| route-quasi-static | min bend radius ratio | 0.98 | 1.36 |
| | max clip load (N) | 4.4 | 1.8 |
| door-hinge-sweep | min bend radius (mm, allowed 72) | 24.7 | 32.0 |
| | steps below allowed bend radius | 240 | 240 |
| | max clip load (N) | 26.0 | 16.3 |
| | min clearance to the moving door (mm) | −0.62 | 5.14 |
| | contact events with moving parts | 1 | 0 |
| | peak contact force (N) | 24.0 | 0.2 |
| seat-track-slide | min bend radius (mm, allowed 54) | 33.7 | 34.6 |
| | steps below allowed bend radius | 179 | 199 |
| | min clearance (mm) | −0.51 | −0.13 |
| | contact events with moving parts | 1 | 1 |
| | peak contact force (N) | 10.4 | 1.4 |
| hose-engine-roll | min bend radius ratio (allowed 160 mm) | 0.76 | 0.75 |
| | min clearance (mm) | −0.98 | −0.93 |
| | max axial force (N) | 54.2 | 49.5 |
| | peak contact force (N) | 40.8 | 34.9 |
| connector-insertion | min bend radius ratio (allowed 60 mm) | 0.235 | 0.236 |
| | max clip load (N) | 252 | 190 |
| | min clearance (mm) | −2.59 | −5.12 |
| | max axial force (N) | 447 | 1005 |
| | steps with interference > 1 mm | 53 | 69 |

What holds:
- Geometry outputs (length, slack, bend radius where the shape is set by the routing) agree
  within a few per cent in the hose, seat and insertion cases.
- No learned rollout penetrates a wall by more than 1 mm.

What does not hold:
- Peak forces (clip loads, contact force, axial force) from the learned rollout are off by a
  factor of 1.3 to 100. Transients in learned steps that are not fully converged produce
  short force spikes. Size clips and check pull-out only from the converged rollout.
- The learned door rollout touches the moving door once (−0.6 mm); the converged one keeps
  5 mm. A clearance check against moving parts needs the converged run or a low fallback.
- connector-insertion pulls the cable through a slot narrower than the connector path needs:
  both rollouts report interference, the converged one deeper (−5 mm, one penetration). This
  is the scenario (stiff penalty against a forced path), not the solver.

### Speed at equal accuracy

From every 10th state of the learned trajectory, L-BFGS runs with 10, 20, 40, 80, 160 and 320
iterations. The match is the smallest budget whose p90 error is at or below the learned p90.

| Case | Learned p90 (mm) | Learned s/step | Matching L-BFGS | L-BFGS s/step | Speedup |
|---|---|---|---|---|---|
| route-dynamic | 4.30 | 1.22 | 80 iterations (3.30 mm) | 5.67 | 4.6× |
| door-hinge-sweep | 3.27 | 0.67 | 40 (2.99 mm) | 2.17 | 3.2× |
| seat-track-slide | 2.35 | 0.43 | 40 (2.14 mm) | 1.39 | 3.3× |
| hose-engine-roll | 0.70 | 0.78 | 40 (0.61 mm) | 1.77 | 2.3× |
| connector-insertion | 1.57 | 0.66 | 40 (1.31 mm) | 2.04 | 3.1× |
| route-quasi-static | 33.0 | 2.17 | 10 (25.0 mm) | 0.90 | 0.4× (slower, and less accurate than every budget) |

The Newton reference costs 0.8 to 6 s per step on the same machine. At accuracy below about
1 mm, L-BFGS needs 80 to 320 iterations, and the learned solver does not reach that accuracy
on its own: use the fallback with a tighter threshold or the converged run.

### Routing file outside the trained layouts

`examples/underbody.csv` (a new underbody layout with a breakout, 40 quasi-static steps, 20
iterations), learned against converged:

| Output | Learned | Converged |
|---|---|---|
| min bend radius ratio | 1.01 | 1.51 |
| max clip load (N) | 5.1 | 2.1 |
| min clearance (mm) | about 3 | about 3 |
| penetrations | 0 | 0 |

The learned solver stays stable and keeps clearance on a layout it was not trained on, but it
reports bends that are too tight and clip loads that are too high, as in the quasi-static
route case.

### Training smoke

`configs/harness.yaml` validates as a `LearnedSolverConfig`. A 20-step CPU smoke run through
`frontier_train` trained on the harness scenarios and wrote a Frontier rollout
(`predictions/route-dynamic.zarr`, scene and topology). Full training is planned on GPU through
the managed cloud.
