# SPDX-License-Identifier: Apache-2.0
"""Command line: run a routing file with a trained solver, and verify a solver.

    frontier-harness run route.json --checkpoint best.pt --out results/
    frontier-harness run route.json --converged --out results/          # Newton, no network
    frontier-harness check --checkpoint best.pt --out verify/ [--case door-hinge-sweep]
    frontier-harness package --checkpoint best.pt --out package/ [--case door-hinge-sweep]

``run`` writes ``<name>.pvd`` with the VTK PolyData files (ParaView), ``<name>.signals.json`` (the
packaging outputs per step and over the run) and, with ``--rollout``, the Frontier rollout
store for the 3D viewer when ``frontier_train`` is installed. ``check`` runs the evaluation
cases of ``configs/harness.yaml`` (or ``--config``) through :func:`.check.check_case` and
writes ``check.json``. ``package`` writes the verification package of each case
(:mod:`.verification`): ``<case>/verify.json``, the learned rollout with its per-vertex error
to the reference as VTK (``<case>/rollout.pvd``), the external reference shapes
(``<case>/heavy_cantilever.vtp``, ``<case>/catenary.vtp``) and, when ``frontier_train`` is
installed, the Frontier rollout store ``predictions/<case>.zarr.tar`` for the run page.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from frontier.solvers import Fallback, Problem, Solver, State, build_problem, rollout, solve

from .check import check_case, converged_step, cycle_metrics, times_of
from .routing import load_routing, problem_from_routing
from .vtk import write_rollout_vtk

CONFIG = Path(__file__).parent / "configs" / "harness.yaml"


def load_solver(path: str | Path, device: str = "cpu") -> Solver:
    """A NeDO checkpoint written by Frontier training (``best.pt``) or a bare state dict."""
    from frontier_nedo import NeDO

    blob = torch.load(path, map_location=device, weights_only=True)
    state = blob.get("model", blob) if isinstance(blob, dict) else blob
    params = (
        dict((blob.get("card") or {}).get("model_params", {})) if isinstance(blob, dict) else {}
    )
    solver = NeDO(**params) if params else NeDO()
    solver.load_state_dict(state)
    return solver.to(device).eval()


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def cmd_run(args: argparse.Namespace) -> int:
    spec = load_routing(args.routing)
    sim = spec.setdefault("simulation", {})
    for key in ("dt", "steps"):
        if getattr(args, key) is not None:
            sim[key] = getattr(args, key)
    if args.quasi_static:
        sim["quasi_static"] = True
    problem = problem_from_routing(spec)
    stepper: Callable[[Problem, State], tuple[State, Any]]
    if args.converged:
        stepper = converged_step
    else:
        if not args.checkpoint:
            print("run: give --checkpoint or --converged", file=sys.stderr)
            return 2
        solver = load_solver(args.checkpoint)
        fb = Fallback(ratio=args.fallback) if args.fallback else None

        def learned(p: Problem, s: State) -> tuple[State, Any]:
            return solve(solver, p, s, iterations=args.iterations, fallback=fb)

        stepper = learned

    traj = rollout(problem, stepper, fields=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    times = [0.0, *times_of(problem, traj)]
    first = problem.signals(problem.initial().x, problem.begin(problem.initial()))
    signals = [first, *traj.signals]
    pvd = write_rollout_vtk(
        problem,
        traj.positions,
        times,
        out,
        problem.name,
        fields=[{}, *traj.fields],
        signals=signals,
        every=args.every,
    )
    summary = {
        "name": problem.name,
        "solver": "converged (Newton, float64)" if args.converged else str(args.checkpoint),
        "steps": len(traj.reports),
        "diverged": traj.diverged,
        "fallback_fraction": sum(r.fell_back for r in traj.reports) / max(len(traj.reports), 1),
        "outputs": cycle_metrics(traj.signals, times[1:], traj.fields, traj.positions),
        "signals": {k: [s.get(k) for s in signals] for k in signals[-1]},
        "times": times,
    }
    (out / f"{problem.name}.signals.json").write_text(json.dumps(_clean(summary), indent=2))
    if args.rollout:
        _write_frontier_rollout(problem, traj, out)
    print(f"wrote {pvd} and {out / (problem.name + '.signals.json')}")
    for k, v in summary["outputs"].items():
        if "/final_" not in k:
            print(f"  {k} = {v:.4g}")
    return 0


def _write_frontier_rollout(problem: Any, traj: Any, out: Path) -> None:
    try:
        from frontier_train.learned_solver.rollout import write_rollout  # type: ignore[import-not-found]
    except ImportError:
        print("--rollout needs frontier_train (the Frontier runtime); skipped", file=sys.stderr)
        return
    result = {
        "frames": traj.positions,
        "reports": traj.reports,
        "signals": traj.signals,
        "fields": traj.fields,
        "failed": None,
    }
    write_rollout(problem, result, out, problem.name)


def _build(name: str, params: dict[str, Any]) -> Any:
    """``harness/<scenario>`` from this package (also when it is not installed), anything
    else through the registry of installed extensions."""
    from .scenarios import PROBLEMS

    gen = torch.Generator().manual_seed(1234)
    collection, _, scenario = name.rpartition("/")
    if collection in ("", "harness"):
        return PROBLEMS[scenario](params, gen)
    return build_problem(name, params, gen)


def cmd_check(args: argparse.Namespace) -> int:
    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text())
    solver = load_solver(args.checkpoint)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for case in cfg["eval"]["cases"]:
        if args.case and case["name"] not in args.case:
            continue
        problem = _build(case["scenario"], case.get("params", {}))
        steps = args.steps or case.get("steps")
        result = check_case(
            solver,
            problem,
            iterations=case.get("iterations", 10),
            steps=steps,
            fallback=case.get("fallback"),
            tolerance=case.get("tolerance"),
            speed=args.speed,
            every=args.every,
        )
        results[case["name"]] = result
        s = result["verify"]
        print(
            f"{case['name']}: error p50/p90/max {s['error'].get('p50', 0) * 1e3:.3f}/"
            f"{s['error'].get('p90', 0) * 1e3:.3f}/{s['error'].get('max', 0) * 1e3:.3f} mm, "
            f"L-BFGS p90 {s.get('baseline_error', {}).get('p90', math.nan) * 1e3:.3f} mm, "
            f"fallback {s['fallback_fraction']:.3f}, penetrations {result['max_penetrations']:.0f}",
            flush=True,
        )
        (out / "check.json").write_text(json.dumps(_clean(results), indent=2))
    return 0


def _calibration_problems(
    scenario: str, params: dict[str, Any], steps: int, draws: int
) -> list[Any]:
    """Other parameter draws of the case's scenario: the simulation mode (``dt``,
    ``quasi_static``) and the step count are kept, everything else is drawn again."""
    from .scenarios import PROBLEMS

    name = scenario.rpartition("/")[2]
    keep = {k: params[k] for k in ("dt", "quasi_static") if k in params}
    return [
        PROBLEMS[name]({**keep, "steps": steps}, torch.Generator().manual_seed(101 + k))
        for k in range(draws)
    ]


def _write_package_files(case: str, problem: Any, result: dict[str, Any], out: Path) -> None:
    from .verification import public
    from .vtk import write_vtp

    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    tr = result["_trace"]
    rows = tr["rows"]
    signals = [dict(s) for s in tr["signals"]]
    for k, s in enumerate(signals):
        r = rows[k - 1] if k > 0 else None
        s["verify/error_mm"] = 1000.0 * r["error"] if r and "error" in r else math.nan
        s["verify/bound_mm"] = 1000.0 * r["bound_per_residual"] if r and "error" in r else math.nan
        s["verify/fell_back"] = float(r["fell_back"]) if r else 0.0
        s["verify/residual_n"] = r["residual"] if r else 0.0
    write_rollout_vtk(
        problem,
        tr["positions"],
        tr["times"],
        folder,
        "rollout",
        fields=tr["fields"],
        signals=signals,
    )
    for name, check in (result.get("external") or {}).items():
        if not isinstance(check, dict) or "_positions" not in check:
            continue
        curves = [("analytic", torch.as_tensor(check["_reference"]))] + list(
            check["_positions"].items()
        )
        pts, cells, ids, offset = [], [], [], 0
        for i, (_, x) in enumerate(curves):
            x = x.double()
            pts.append(x)
            cells.append(list(range(offset, offset + x.shape[0])))
            ids.append(torch.full((x.shape[0],), float(i)))
            offset += x.shape[0]
        write_vtp(
            folder / f"{name}.vtp",
            torch.cat(pts),
            cells,
            "Lines",
            {"curve": torch.cat(ids)},
            {f"curve_{i}_{label}": float(i) for i, (label, _) in enumerate(curves)},
        )
    (folder / "verify.json").write_text(json.dumps(public(result), indent=2))
    try:
        from frontier_train.learned_solver.rollout import write_rollout  # type: ignore[import-not-found]
    except ImportError:
        print("the Frontier rollout store needs frontier_train; skipped", file=sys.stderr)
        return
    acc = result["accuracy"]
    cov = result["coverage"]
    summary = {
        "steps_completed": float(acc["steps"]),
        "residual_ratio": acc["residual_ratio"].get("p50", math.nan),
        "residual_ratio_p90": acc["residual_ratio"].get("p90", math.nan),
        "lbfgs_residual_ratio": acc.get("lbfgs_residual_ratio", {}).get("p50", math.nan),
        "step_error_rms_mm": acc["error_rms_mm"].get("p50", math.nan),
        "step_error_rms_mm_max": acc["error_rms_mm"].get("max", math.nan),
        "step_error_max_mm_p90": acc["error_max_mm"].get("p90", math.nan),
        "lbfgs_step_error_max_mm_p90": acc.get("lbfgs_error_max_mm", {}).get("p90", math.nan),
        "ms_per_step": acc["ms_per_step"],
        "lbfgs_ms_per_step": acc.get("lbfgs_ms_per_step", math.nan),
        "reference_ms_per_step": acc["reference_ms_per_step"],
        "fallback_fraction": acc["fallback_fraction"],
        "obstacle_penetrations": max(s.get("harness/penetrations", 0.0) for s in signals),
        "conformal_bound_mm": cov.get("absolute_bound_mm", math.nan),
        "conformal_coverage": cov.get("absolute_coverage", math.nan),
        "conformal_residual_coverage": cov.get("per_residual_coverage", math.nan),
    }
    fields: dict[str, list[Any]] = {}
    for f in tr["fields"]:
        for key, v in f.items():
            fields.setdefault(key, []).append(v.detach().cpu().numpy())
    keys = sorted({k for s in signals for k in s})
    payload = {
        "frames": [x.numpy() for x in tr["positions"]],
        "times": tr["times"],
        "fields": {k: v for k, v in fields.items() if len(v) == len(tr["positions"])},
        "signals": {k: [float(s.get(k, math.nan)) for s in signals] for k in keys},
        "failed": None,
    }
    write_rollout(problem, payload, out, case, summary=public(summary))


def cmd_package(args: argparse.Namespace) -> int:
    import yaml

    from .verification import lineage, public, verify_case

    cfg = yaml.safe_load(Path(args.config).read_text())
    solver = load_solver(args.checkpoint)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index: dict[str, Any] = {"lineage": lineage(args.checkpoint), "cases": {}}
    for case in cfg["eval"]["cases"]:
        if args.case and case["name"] not in args.case:
            continue
        params = case.get("params", {})
        problem = _build(case["scenario"], params)
        steps = args.steps or case.get("steps") or problem.steps
        calibration = _calibration_problems(case["scenario"], params, steps, args.draws)
        result = verify_case(
            solver,
            problem,
            calibration,
            iterations=case.get("iterations", 10),
            steps=steps,
            fallback=case.get("fallback"),
            tolerance=case.get("tolerance"),
            calibration_every=args.calibration_every,
            period=params.get("period"),
            external=not args.no_external,
        )
        result["case"] = {"name": case["name"], "scenario": case["scenario"], "params": params}
        _write_package_files(case["name"], problem, result, out)
        index["cases"][case["name"]] = public(
            {k: v for k, v in result.items() if k not in ("_trace",)}
        )
        acc, cov = result["accuracy"], result["coverage"]
        print(
            f"{case['name']}: error p90 {acc['error_max_mm'].get('p90', math.nan):.3f} mm, "
            f"bound {cov.get('absolute_bound_mm', math.nan):.3f} mm "
            f"(coverage {cov.get('absolute_coverage', math.nan):.2f}), "
            f"fallback {acc['fallback_fraction']:.3f}",
            flush=True,
        )
        (out / f"package-{args.tag}.json").write_text(json.dumps(index, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="frontier-harness", description=(__doc__ or "").split("\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a routing file (JSON or centre-line CSV)")
    run.add_argument("routing")
    run.add_argument("--checkpoint")
    run.add_argument("--converged", action="store_true", help="Newton reference, no network")
    run.add_argument("--iterations", type=int, default=10)
    run.add_argument(
        "--fallback",
        type=float,
        default=0.05,
        help="hand a step to L-BFGS above this residual ratio (0: off)",
    )
    run.add_argument("--dt", type=float)
    run.add_argument("--steps", type=int)
    run.add_argument("--quasi-static", action="store_true")
    run.add_argument("--every", type=int, default=1, help="write every n-th step")
    run.add_argument("--rollout", action="store_true", help="also write the Frontier rollout")
    run.add_argument("--out", default="harness-results")
    check = sub.add_parser("check", help="verify a solver on the evaluation cases")
    check.add_argument("--checkpoint", required=True)
    check.add_argument("--config", default=str(CONFIG))
    check.add_argument("--case", action="append")
    check.add_argument("--steps", type=int, help="limit the steps per case")
    check.add_argument("--speed", action="store_true", help="L-BFGS budget at equal accuracy")
    check.add_argument("--every", type=int, default=10)
    check.add_argument("--out", default="harness-check")
    pkg = sub.add_parser("package", help="verification package of each evaluation case")
    pkg.add_argument("--checkpoint", required=True)
    pkg.add_argument("--config", default=str(CONFIG))
    pkg.add_argument("--case", action="append")
    pkg.add_argument("--steps", type=int, help="limit the steps per case")
    pkg.add_argument("--draws", type=int, default=4, help="calibration trajectories per case")
    pkg.add_argument(
        "--calibration-every", type=int, default=2, help="reference every n-th calibration step"
    )
    pkg.add_argument("--no-external", action="store_true", help="skip the analytic checks")
    pkg.add_argument("--tag", default="all", help="name of the index file package-<tag>.json")
    pkg.add_argument("--out", default="harness-package")
    args = parser.parse_args(argv)
    commands = {"run": cmd_run, "check": cmd_check, "package": cmd_package}
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
