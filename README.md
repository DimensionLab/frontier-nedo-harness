# Harness routing for Frontier

Cable, hose and wiring-harness routing for packaging checks in vehicles and aircraft: wire
bundles, branched harnesses and coolant hoses with connectors, clips, ties and breakouts,
against fixed walls and brackets and against moving parts (door hinge, seat track, engine
roll) and assembly paths. Each time or load step is an implicit-Euler minimisation that a
learned iterative solver (`frontier-nedo`) solves from energy gradients; a converged float64
Newton solve is the reference it is checked against.

Apache-2.0. Built on the Frontier SDK (`frontier.solvers`) and `frontier-nedo`.

## Install

Into the Frontier runtime, next to `frontier-nedo`:

```bash
pip install git+https://github.com/DimensionLab/frontier-nedo
pip install git+https://github.com/DimensionLab/frontier-nedo-harness
python -m frontier_plugins --json   # shows frontier-nedo-harness and its API range
```

The problems are then `harness/<scenario>` in any learned-solver job.

## Use

### A routing file

```bash
frontier-harness run examples/door_harness.json --checkpoint best.pt --out results/
frontier-harness run examples/underbody.json --converged --out results/   # Newton, no network
```

`run` writes `results/<name>.pvd` with one `.vtp` file per step for the cables and for each
obstacle (ParaView: *File > Open* the `.pvd`, press play; *Tube* filter with *Vary Radius: By
Absolute Scalar* on `radius` shows the cables at their diameter). `results/<name>.signals.json`
holds the outputs per step and over the run. `--rollout` also writes the Frontier rollout
store for the 3D viewer when the Frontier runtime (`frontier_train`) is installed.
`--fallback 0.05` (default) hands a step to L-BFGS when the learned updates leave more than
5 % of the start residual.

**Routing JSON** (lengths in `units`, `m` or `mm`; stiffness and density in SI):

```json
{
  "units": "mm",
  "sections": {"trunk": {"type": "bundle", "diameter": 12, "modulus": 2.0e6}},
  "cables": [{"name": "trunk", "section": "trunk", "points": [[0, 0, 300], [1000, 0, 300]],
              "slack": 1.04, "start": {"connector": true}, "end": {"connector": true}}],
  "clips": [{"cable": "trunk", "at": [330, 0, 300], "axis": [1, 0, 0]}],
  "obstacles": [{"name": "floor", "kind": "plane", "point": [0, 0, 0], "normal": [0, 0, 1]}],
  "motions": {"door": {"type": "hinge", "pivot": [0, 0, 0], "axis": [0, 0, 1],
                       "angle_deg": 65, "period": 2.0, "profile": "cycle"}},
  "simulation": {"dt": 0.05, "steps": 40, "quasi_static": true}
}
```

Sections: `bundle` (diameter, effective modulus, `min_bend_ratio`), `hose` (outer diameter,
wall, modulus) or `custom` (measured `ei`, `ea`, `linear_density`, `min_bend_radius`).
Cables: a polyline as routed (its length is the cable length), or two points and `slack`
(a sagging start shape). `branch_of` starts a branch on another cable. Connectors, clips and
obstacles (`plane`, `box`, `capsule`, `sphere`) take a `motion` (`hinge` or `slide`, profile
`cycle`, `sine` or `ramp`). The full format is in `frontier_nedo_harness/routing.py`.

**Centre-line CSV**, as exported from a STEP harness model, one row per point:

```csv
kind,name,x,y,z,ax,ay,az,section
point,trunk,0,0,300,,,,trunk
point,trunk,330,0,292,,,,trunk
breakout,branch,810,0,272,,,,branch
point,branch,870,220,120,,,,branch
connector,trunk,0,0,300,,,,
clip,trunk,330,0,292,1,0,0,
```

A JSON file names it with `"centerlines_csv"` and adds sections, obstacles and motions
(`examples/underbody.json`).

### In Python or a Frontier job

```python
import torch
from frontier.solvers import build_problem, rollout, solve

problem = build_problem(
    "harness/harness_door", {"open_angle": 1.2, "period": 2.0}, torch.Generator().manual_seed(0)
)
traj = rollout(problem, lambda p, s: solve(solver, p, s, iterations=10))
traj.signals[-1]["harness/min_clearance_moving_mm"]
```

`configs/harness.yaml` is the training job (`task: learned_solver`, solver `nedo`, the
five scenarios plus `nedo/cable_hang`) with six evaluation cases. Train it on a GPU through
the Frontier managed cloud; on a CPU it runs, slowly.

## Scenarios

| Problem | Content | Motion |
|---|---|---|
| `harness/harness_route` | Trunk with two rail clips, breakout to a second connector, thin bundle tied to the trunk twice; floor, body side, cross-member, bracket | gravity, dynamic or quasi-static |
| `harness/harness_door` | Bundle from A-pillar to door through two clips, hinge pin, door check | door opens 46° to 72° and closes |
| `harness/harness_seat` | Floor run with a service loop to a seat connector | seat slides ±80 to ±140 mm |
| `harness/hose_engine` | Moulded coolant hose engine to radiator, cross-member | engine rolls 3° to 8° and back |
| `harness/harness_insertion` | Connector carried through a slot in a bracket plate | assembly path |
| `harness/route` | Any routing file (`path` or `routing` parameter) | as in the file |

Parameters not given are drawn at random in the trained ranges (`scenarios.py`).

### Obstacle contact

By default a cable vertex inside its radius of an obstacle pays a cubic penalty of stiffness
`contact_stiffness` (1e7 N/m² in the eval cases).

`contact: cubic` uses Ando's cubic barrier instead. It is the same cubic, shifted
outward by `gap_ratio` cable radii (default 1). Its stiffness is set by what the cable
pushes against: the vertex's inertia plus its own bending stiffness across the vertex,
`m / dt² + 19 EI / l³`. With `contact_stiffness_scale` (default 1) that stiffness can be
scaled. On `route-dynamic` this lowers the third obstacle group from 1e7 to 6.4e5 and its
largest curvature about eightfold. Cable-cable contact keeps the penalty.

A routing file takes it as `"contact": {"kind": "cubic", "gap_ratio": 1}`, and
`harness/route` also as the `contact` and `gap_ratio` parameters.

The barrier holds a contacting cable off the obstacle by up to its width, `gap_ratio` cable
radii (6 mm for the 12 mm trunk at `gap_ratio` 1), so this is a different contact model, not a
refinement. **`harness/min_clearance_mm` reads up to one barrier width higher than with the
penalty.** It is the geometric gap from the cable surface in both models, and a cable resting
on the barrier shows that gap rather than contact. The signal `harness/contact_barrier_mm`
gives the width (0 for the penalty). Read clearances below it as contact. Measured on `route-dynamic` (eval case
`route-dynamic-cubic`), with the network trained on the penalty and no fallback. The ratio
is the residual ratio p90 at 4 B (40 iterations) against the float64 reference of the same
contact model:

| contact | ratio p90 | steps reaching 1e-2 | offset from the penalty path |
|---|---|---|---|
| penalty | 0.1 to 0.3 | 18 to 32 % | — |
| cubic, `gap_ratio` 0.25 | 0.036 | 22 % | up to 4.6 mm, on the contacting vertices |
| cubic, `gap_ratio` 1 | 0.011 | 92 % | up to 11 mm, on the 10 contacting vertices; median vertex 0.1 mm |

With `gap_ratio` 1 the learned step meets the 1 mm error bound at 4 B (0.5 mm). It also
reaches 1e-2 faster than Newton and L-BFGS on the same host (154 ms against 255 and 515 ms).
The penalty stays the default.

## Outputs

Per step (`problem.signals`, units in the key):

| Signal | Meaning |
|---|---|
| `harness/min_clearance_mm`, `harness/min_clearance_moving_mm` | Cable surface to fixed / moving obstacles; negative is contact overlap |
| `harness/penetrations` | Rod centre-line points inside an obstacle (a pass-through) |
| `harness/contact_force_n` | Total obstacle contact force |
| `harness/min_bend_radius_mm`, `harness/allowed_bend_radius_mm`, `harness/min_bend_radius_ratio` | Smallest bend radius, the allowed one, their ratio (below 1 violates the rule) |
| `harness/max_clip_load_n`, `harness/clip_load_n/<clip>` | Clip reaction forces |
| `harness/max_tie_load_n` | Tie forces |
| `harness/max_axial_force_n`, `harness/max_axial_strain` | Axial force; strain from that force over the physical EA |
| `harness/length_m`, `harness/min_span_slack` | Cable length; length over straight distance of the tightest span between held points |

Over a run (`check.cycle_metrics`): extremes and final values, steps with interference
deeper than 1 mm, contact events with moving parts, steps below the allowed bend radius,
location and time of the peak contact force.

## Verification

`frontier-harness check --checkpoint best.pt --speed` runs the six cases of
`configs/harness.yaml` through `frontier_nedo_harness.check.check_case`:

1. `frontier.solvers.verify`: each step of the learned trajectory is solved by the learned
   solver, by the float64 reference and by L-BFGS with the same iterations. Error = largest
   vertex distance to the reference after one step.
2. A learned rollout and a converged rollout from the same start, compared on every output.
3. With `--speed`: from every 10th state, L-BFGS with 10 to 320 iterations; the smallest
   budget whose p90 error is at or below the learned p90 error, and the time per step of
   both at that accuracy.

The reference is Newton's method in float64 (`frontier_nedo.rod_newton`, sparse Hessian from
coloured products) to an absolute residual of 1e-6 N. The L-BFGS reference stops far from
equilibrium on stiff rods (its tolerance is relative to the start residual). `verify` uses
Newton through `Problem.converge`, which needs a Frontier SDK with that hook; with an older
SDK the report says `"reference": "lbfgs"`.

`frontier-harness package --checkpoint best.pt` writes the verification package of each case
(`frontier_nedo_harness.verification`):

- the model lineage (checkpoint hash, training card) and the solver settings;
- per-step error and residual against the Newton reference, with the per-vertex error as a
  VTK field and in the Frontier rollout store the run page shows;
- split conformal error bounds calibrated on other parameter draws, and their coverage;
- where the solver falls back (time, contact, moving parts);
- the heavy elastica and the catenary (`frontier_nedo_harness.references`) as external
  references, with the case's own section and spacing.

Results: see `VERIFY.md`.

## Limits

- No torsion; the section is isotropic. Twist-driven loops of thick bundles are not modelled.
- Axial stiffness in the solve is `min(EA, 100 EI / l²)` (`l` the vertex spacing); axial
  strain is reported from the force over the real EA, so a pulled bundle stretches too much
  in the geometry but not in the reported strain.
- Under tension a bundle stretches more than the real one: 0.2 to 0.6 % for 9 to 12 mm
  bundles hanging over 1.8 m, several per cent for 5 mm. Sag under tension is slightly
  too large (catenary check in `VERIFY.md`).
- One effective modulus per bundle (2 MPa default: EI 6.1e-5 N m² at 5 mm, 9.8e-4 at 10 mm,
  7.9e-2 at 30 mm). Measured bundles differ by a factor of several; set `modulus` or a
  `custom` section from measurements. No temperature dependence, creep or set.
- Clips are springs on a point with tangent alignment (2e4 N/m default); no opening force, no
  slip along the clip. Clips with a fixed axis pre-load a cable that does not run along it.
- Self contact is not checked within six radii along the rod, so a tied branch next to the
  trunk does not report contact with it.
- Penalty contact overlaps a few millimetres at peak loads; clearance margins below about
  1 mm are within that compliance.
- The start geometry is straight pieces, parabolas or the routed polyline. Corners tighter
  than the allowed bend radius relax in the first steps.
- Peak forces from a learned rollout (clip loads, contact and axial forces during motion)
  are not converged values; size clips and check pull-out with the converged run
  (`--converged`) or with `--fallback` set low.
- The current checkpoint does not solve quasi-static load steps: it leaves 20 to 30 mm with
  a residual small enough that the fallback does not trigger (`VERIFY.md`). Use the converged
  run for quasi-static routing.
- A trained solver holds inside the trained parameter ranges and the scenario layouts. A new
  layout from a routing file needs the fallback, training on it, or the converged run.

## Test

```bash
python -m pytest -q tests
```

## Licence

Apache-2.0 (`LICENSE`).
