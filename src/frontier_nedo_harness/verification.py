# SPDX-License-Identifier: Apache-2.0
"""Verification package of a learned harness solver, case by case.

For one evaluation case, :func:`verify_case` collects:

- **Lineage** (:func:`lineage`): checkpoint hash and the training card (run, step, commit,
  parameters, scenarios).
- **Solver settings**: iterations per step, fallback threshold, tolerance, reference.
- **Accuracy** (:func:`trace`): along the learned trajectory every step is also solved by
  the float64 Newton reference (and by L-BFGS at the same iterations). Per step: the largest
  and RMS vertex distance to the reference, the residual (N) and residual ratio, whether
  the step fell back, and the per-vertex error as a field.
- **Uncertainty** (:func:`calibrate`, :func:`coverage`): split conformal bounds on the
  per-step error, calibrated on trajectories of other parameter draws of the same scenario
  (not the evaluation case). Two scores: the error itself (a constant bound) and the error
  over the residual after the step (a bound that scales with the residual, known at run
  time). Coverage is measured on the evaluation case.
- **Fallback** (:func:`fallback_report`): where the steps fell back, in time and in the
  state (contact, moving parts).
- **External reference** (:func:`external_checks`): the heavy elastica and the catenary of
  :mod:`.references`, with the trunk section and vertex spacing of the case, solved by the
  Newton reference and by the learned solver.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from frontier.solvers import Fallback, Problem, Solver, baseline, solve
from frontier.solvers.problem import Step

from .builder import HarnessProblem
from .check import converged_step, learned_stepper, reference_method
from .references import (
    G,
    cantilever_length,
    cantilever_problem,
    catenary,
    catenary_problem,
    compare_shape,
    heavy_elastica,
    settle,
)
from .sections import Section, custom

ALPHA = 0.1  # conformal miscoverage: bounds hold for 90 % of steps


# --------------------------------------------------------------------------------------
# lineage


def lineage(checkpoint: str | Path) -> dict[str, Any]:
    """Where the model comes from: file hash and the card Frontier training writes."""
    path = Path(checkpoint)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    blob = torch.load(path, map_location="cpu", weights_only=False)
    card = dict(blob.get("card") or {}) if isinstance(blob, dict) else {}
    config = card.get("config") or {}
    train = config.get("train", {}) if isinstance(config, dict) else {}
    scenarios = config.get("scenarios", []) if isinstance(config, dict) else []
    n_params = card.get("n_params")
    if n_params is None and isinstance(blob, dict) and "model" in blob:
        n_params = sum(int(v.numel()) for v in blob["model"].values())
    return {
        "checkpoint": path.name,
        "sha256": digest,
        "model": card.get("model_name"),
        "model_params": card.get("model_params"),
        "parameters": n_params,
        "training_step": card.get("step"),
        "training_steps_planned": train.get("steps"),
        "training_device": train.get("device"),
        "frontier_run_id": card.get("frontier_run_id"),
        "git_sha": card.get("git_sha"),
        "frontier_train_version": card.get("frontier_train_version"),
        "scenarios": [
            {"name": s.get("name"), "weight": s.get("weight"), "params": s.get("params", {})}
            for s in scenarios
            if isinstance(s, dict)
        ],
        "metrics": card.get("metrics"),
    }


# --------------------------------------------------------------------------------------
# accuracy along the learned trajectory


def trace(
    solver: Solver,
    problem: Problem,
    *,
    iterations: int,
    steps: int,
    fallback: float | None = None,
    with_baseline: bool = True,
    every: int = 1,
    record: bool = True,
) -> dict[str, Any]:
    """Learned rollout; at every ``every``-th step also the Newton reference (and L-BFGS at
    the same iterations) from the same state. Returns per-step ``rows``, ``positions``,
    ``times``, ``fields`` (with ``error_to_reference_mm``) and ``signals``."""
    fb = Fallback(ratio=fallback) if fallback is not None else None
    state = problem.initial()
    free = problem.free
    first = Step(state, state.x, problem.dt, state.t)
    positions = [state.x.detach().cpu()]
    times = [float(state.t)]
    fields: list[dict[str, torch.Tensor]] = []
    if record:
        f0 = {k: v.cpu() for k, v in problem.fields(state.x, first).items()}
        f0["error_to_reference_mm"] = torch.zeros(state.x.shape[0])
        fields.append(f0)
    signals = [dict(problem.signals(state.x, first))]
    rows: list[dict[str, Any]] = []
    diverged = False
    for k in range(steps):
        checked = (k + 1) % max(every, 1) == 0
        ref = base = ref_report = base_report = None
        if checked:
            ref, ref_report = converged_step(problem, state)
            if with_baseline:
                base, base_report = baseline(problem, state, iterations=iterations)
        nxt, report = solve(solver, problem, state, iterations=iterations, fallback=fb)
        if problem.diverged(nxt.x):
            diverged = True
            break
        here = Step(nxt, nxt.x, problem.dt, nxt.t)
        d = torch.zeros(nxt.x.shape[0], dtype=torch.float64)
        row: dict[str, Any] = {
            "step": k + 1,
            "t": float(nxt.t),
            "residual": report.residual,
            "residual0": report.residual0,
            "ratio": report.ratio,
            "fell_back": bool(report.fell_back),
            "seconds": report.seconds,
        }
        if ref is not None and ref_report is not None:
            d = (nxt.x.double().cpu() - ref.x.double().cpu()).norm(dim=-1)
            d = torch.where(free.cpu(), d, torch.zeros_like(d))
            row.update(
                {
                    "error": float(d.max()),
                    "rms": float(d[free.cpu()].square().mean().sqrt()),
                    "reference_seconds": ref_report.seconds,
                    "reference_iterations": ref_report.iterations,
                    "reference_residual": ref_report.residual,
                }
            )
            if base is not None and base_report is not None:
                db = (base.x.double().cpu() - ref.x.double().cpu()).norm(dim=-1)
                db = torch.where(free.cpu(), db, torch.zeros_like(db))
                row.update(
                    {
                        "baseline_error": float(db.max()),
                        "baseline_rms": float(db[free.cpu()].square().mean().sqrt()),
                        "baseline_ratio": base_report.ratio,
                        "baseline_seconds": base_report.seconds,
                    }
                )
        rows.append(row)
        positions.append(nxt.x.detach().cpu())
        times.append(float(nxt.t))
        if record:
            f = {key: v.cpu() for key, v in problem.fields(nxt.x, here).items()}
            f["error_to_reference_mm"] = (1000.0 * d).float()
            fields.append(f)
        signals.append(dict(problem.signals(nxt.x, here)))
        state = nxt
    return {
        "rows": rows,
        "positions": positions,
        "times": times,
        "fields": fields,
        "signals": signals,
        "diverged": diverged,
    }


def _q(values: Sequence[float]) -> dict[str, float]:
    v = np.asarray([x for x in values if math.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {}
    return {
        "p50": float(np.quantile(v, 0.5)),
        "p90": float(np.quantile(v, 0.9)),
        "p99": float(np.quantile(v, 0.99)),
        "max": float(v.max()),
    }


def accuracy(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Quantiles of the per-step comparisons (errors in mm, residuals in N)."""
    checked = [r for r in rows if "error" in r]
    mm = 1000.0
    out: dict[str, Any] = {
        "steps": len(rows),
        "checked_steps": len(checked),
        "error_max_mm": {k: mm * v for k, v in _q([r["error"] for r in checked]).items()},
        "error_rms_mm": {k: mm * v for k, v in _q([r["rms"] for r in checked]).items()},
        "residual_n": _q([r["residual"] for r in rows]),
        "residual_ratio": _q([r["ratio"] for r in rows if r["residual0"] > 0]),
        "reference_residual_n": _q([r["reference_residual"] for r in checked]),
        "fallback_fraction": float(np.mean([r["fell_back"] for r in rows])) if rows else 0.0,
        "ms_per_step": 1000.0 * float(np.mean([r["seconds"] for r in rows])) if rows else 0.0,
        "reference_ms_per_step": 1000.0 * float(np.mean([r["reference_seconds"] for r in checked]))
        if checked
        else math.nan,
    }
    based = [r for r in checked if "baseline_error" in r]
    if based:
        out["lbfgs_error_max_mm"] = {
            k: mm * v for k, v in _q([r["baseline_error"] for r in based]).items()
        }
        out["lbfgs_error_rms_mm"] = {
            k: mm * v for k, v in _q([r["baseline_rms"] for r in based]).items()
        }
        out["lbfgs_residual_ratio"] = _q([r["baseline_ratio"] for r in based])
        out["lbfgs_ms_per_step"] = 1000.0 * float(np.mean([r["baseline_seconds"] for r in based]))
    return out


# --------------------------------------------------------------------------------------
# conformal bounds


def conformal_quantile(scores: Sequence[float], alpha: float = ALPHA) -> float:
    """Split conformal quantile: the ``ceil((n + 1)(1 - alpha))``-th smallest score, or
    infinity when there are too few scores."""
    s = np.sort(np.asarray(scores, dtype=np.float64))
    k = math.ceil((s.size + 1) * (1.0 - alpha))
    return float(s[k - 1]) if 0 < k <= s.size else math.inf


def _scaled(row: dict[str, Any]) -> float:
    return row["error"] / max(row["residual"], 1e-12)


def calibrate(traces: Sequence[Sequence[dict[str, Any]]], alpha: float = ALPHA) -> dict[str, Any]:
    """Bounds from the checked steps of calibration trajectories: ``absolute`` (m) and
    ``per_residual`` (m per N of residual after the step)."""
    rows = [r for t in traces for r in t if "error" in r]
    return {
        "alpha": alpha,
        "trajectories": len(traces),
        "steps": len(rows),
        "absolute_m": conformal_quantile([r["error"] for r in rows], alpha),
        "per_residual_m_per_n": conformal_quantile([_scaled(r) for r in rows], alpha),
    }


def bound_of(row: dict[str, Any], cal: dict[str, Any]) -> tuple[float, float]:
    """The two bounds (m) for one step."""
    return cal["absolute_m"], cal["per_residual_m_per_n"] * row["residual"]


def coverage(rows: Sequence[dict[str, Any]], cal: dict[str, Any]) -> dict[str, float]:
    """Share of the checked steps whose error is within each bound, and the bound sizes."""
    checked = [r for r in rows if "error" in r]
    if not checked:
        return {}
    a = [bound_of(r, cal) for r in checked]
    return {
        "absolute_coverage": float(
            np.mean([r["error"] <= b[0] for r, b in zip(checked, a, strict=True)])
        ),
        "absolute_bound_mm": 1000.0 * cal["absolute_m"],
        "per_residual_coverage": float(
            np.mean([r["error"] <= b[1] for r, b in zip(checked, a, strict=True)])
        ),
        "per_residual_bound_mm_p50": 1000.0 * float(np.median([b[1] for b in a])),
        "per_residual_bound_mm_p90": 1000.0 * float(np.quantile([b[1] for b in a], 0.9)),
    }


# --------------------------------------------------------------------------------------
# where it falls back


def fallback_report(
    rows: Sequence[dict[str, Any]], signals: Sequence[dict[str, float]], period: float | None
) -> dict[str, Any]:
    """Runs of consecutive fallback steps (time ranges), and how often steps in contact or
    near moving parts fell back compared with the others."""
    spans: list[dict[str, float]] = []
    start = None
    for i, r in enumerate(rows):
        if r["fell_back"] and start is None:
            start = i
        if start is not None and (not r["fell_back"] or i == len(rows) - 1):
            end = i if r["fell_back"] else i - 1
            spans.append(
                {"from_s": rows[start]["t"], "to_s": rows[end]["t"], "steps": end - start + 1}
            )
            start = None
    sig = signals[1 : len(rows) + 1]

    def rate(mask: list[bool]) -> float | None:
        picked = [r["fell_back"] for r, m in zip(rows, mask, strict=True) if m]
        return float(np.mean(picked)) if picked else None

    contact = [s.get("harness/contact_force_n", 0.0) > 0.0 for s in sig]
    moving = [s.get("harness/min_clearance_moving_mm", math.inf) < 5.0 for s in sig]
    out: dict[str, Any] = {
        "fallback_steps": int(sum(r["fell_back"] for r in rows)),
        "spans": spans,
        "rate_in_contact": rate(contact),
        "rate_out_of_contact": rate([not c for c in contact]),
        "rate_within_5mm_of_moving_parts": rate(moving),
        "rate_first_tenth": rate([i < max(len(rows) // 10, 1) for i in range(len(rows))]),
        "residual0_n_fallback": _q([r["residual0"] for r in rows if r["fell_back"]]),
        "residual0_n_other": _q([r["residual0"] for r in rows if not r["fell_back"]]),
    }
    if period:
        phases = [((r["t"] % period) / period) for r in rows if r["fell_back"]]
        out["cycle_phase_of_fallback"] = _q(phases)
    return out


# --------------------------------------------------------------------------------------
# external references


def trunk_section(problem: Problem) -> tuple[Section, float]:
    """Section and vertex spacing of the first cable of a harness problem, read back from
    the built problem (bending stiffness, mass per length, radius, allowed radius)."""
    if not isinstance(problem, HarnessProblem) or problem.harness is None:
        raise ValueError(f"{getattr(problem, 'name', problem)}: not a harness problem")
    info = problem.harness
    if info.rod is None:
        raise ValueError(f"{problem.name}: the harness has no rod network")
    rod = info.rod
    chain = info.chains[0]
    a, b = chain[1], chain[2]
    rest = problem.scene.rest.double()
    spacing = float((rest[b] - rest[a]).norm())
    bend = int(((rod.bends[:, 1] == chain[2]) & (rod.bends[:, 0] == chain[1])).nonzero()[0, 0])
    seg = int(((rod.segments[:, 0] == a) & (rod.segments[:, 1] == b)).nonzero()[0, 0])
    ei = float(rod.ei[bend])
    ea = float(rod.ea_physical[seg]) if rod.ea_physical is not None else 1e9
    mass = problem.scene.mass.double()
    rho = float(mass[chain[3]]) / spacing  # an interior vertex carries one segment of mass
    diameter = 2.0 * float(info.radius[chain[2]])
    allowed = float(rod.min_bend_radius[bend]) if rod.min_bend_radius is not None else 0.0
    return custom(diameter, ei, ea, rho, min_bend_radius=allowed or None), spacing


def _shape_check(
    problem: HarnessProblem,
    s_ref: np.ndarray,
    p_ref: np.ndarray,
    solver: Solver | None,
    *,
    iterations: int,
    fallback: float | None,
    offset: float = 0.0,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_steps: int = 400,
    learned_steps: int = 200,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    newton, n_steps, n_move = settle(problem, converged_step, max_steps=max_steps)
    out: dict[str, Any] = {
        "vertices": int(problem.scene.rest.shape[0]),
        "newton": {
            **compare_shape(newton.x, s_ref, p_ref, offset=offset, origin=origin),
            "steps": n_steps,
            "last_move_m": n_move,
            "seconds": time.perf_counter() - t0,
        },
        "_positions": {"newton": newton.x.detach().cpu()},
    }
    if solver is not None:
        for label, fb in (("learned", None), ("learned_fallback", fallback)):
            t0 = time.perf_counter()
            stepper = learned_stepper(
                solver, iterations, Fallback(ratio=fb) if fb is not None else None
            )
            x, k, move = settle(problem, stepper, max_steps=learned_steps, tolerance=1e-6)
            out[label] = {
                **compare_shape(x.x, s_ref, p_ref, offset=offset, origin=origin),
                "steps": k,
                "last_move_m": move,
                "settled": move < 1e-6,
                "distance_to_newton_m": float(
                    (x.x.double() - newton.x.double()).norm(dim=-1).max()
                ),
                "seconds": time.perf_counter() - t0,
            }
            out["_positions"][label] = x.x.detach().cpu()
    return out


def external_checks(
    problem: Problem,
    solver: Solver | None,
    *,
    iterations: int,
    fallback: float | None,
    load: float = 6.0,
    span_over_length: float = 0.9,
) -> dict[str, Any]:
    """The heavy elastica and the catenary with the case's trunk section and spacing."""
    section, spacing = trunk_section(problem)
    w = section.linear_density * G
    length = cantilever_length(section, load)
    cp = cantilever_problem(section, spacing, length)
    x0 = cp.initial().x.double()
    clamp = float((x0[1] - x0[0]).norm())
    s_ref, p_ref = heavy_elastica(length - clamp / 2, w, section.ei)
    cant = _shape_check(
        cp,
        s_ref,
        p_ref,
        solver,
        iterations=iterations,
        fallback=fallback,
        offset=clamp / 2,
        origin=(clamp / 2, 0.0, 0.0),
    )
    cant["setup"] = {
        "length_m": length,
        "load_wl3_over_ei": load,
        "ei_nm2": section.ei,
        "weight_n_per_m": w,
        "spacing_m": spacing,
        "diameter_m": section.diameter,
        "note": "clamp at the midpoint of the two pinned connector vertices",
    }
    cant["_reference"] = p_ref + np.array([clamp / 2, 0.0, 0.0])
    # catenary: 2 m of cable over a 1.8 m span by default
    chain_length = max(2.0, 40 * spacing)
    span = span_over_length * chain_length
    kp = catenary_problem(section, spacing, span, chain_length)
    s_c, p_c = catenary(span, chain_length)
    cat = _shape_check(kp, s_c, p_c, solver, iterations=iterations, fallback=fallback)
    a_tension = _catenary_tension(span, chain_length) * w
    cat["setup"] = {
        "span_m": span,
        "length_m": chain_length,
        "spacing_m": spacing,
        "horizontal_tension_n": a_tension,
        "bending_length_m": math.sqrt(section.ei / a_tension),
        "note": "pins without moment; bending stiffness is kept, so the shape departs from "
        "the catenary over about one bending length at each pin",
    }
    cat["_reference"] = p_c
    # the same chain with the physical axial stiffness: separates stretch from bending
    stiff = catenary_problem(section, spacing, span, chain_length, axial_ratio=1e6)
    physical, n_steps, _ = settle(stiff, converged_step)
    cat["newton_physical_axial"] = {
        **compare_shape(physical.x, s_c, p_c),
        "steps": n_steps,
    }
    cat["_positions"]["newton_physical_axial"] = physical.x.detach().cpu()
    return {"section": section.__dict__, "heavy_cantilever": cant, "catenary": cat}


def _catenary_tension(span: float, length: float) -> float:
    """The catenary parameter ``a`` (horizontal tension over weight per length)."""
    lo, hi = 1e-6 * span, 1e6 * span
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if 2 * mid * math.sinh(span / (2 * mid)) > length else (lo, mid)
    return math.sqrt(lo * hi)


# --------------------------------------------------------------------------------------
# one case


def verify_case(
    solver: Solver,
    problem: Problem,
    calibration: Sequence[Problem],
    *,
    iterations: int,
    steps: int,
    fallback: float | None,
    tolerance: float | None,
    every: int = 1,
    calibration_every: int = 2,
    period: float | None = None,
    external: bool = True,
) -> dict[str, Any]:
    """Everything in the module docstring for one case. Keys starting with ``_`` hold
    arrays for files (trajectory, reference shapes), not report numbers."""
    t0 = time.perf_counter()
    main = trace(
        solver, problem, iterations=iterations, steps=steps, fallback=fallback, every=every
    )
    cal_traces = []
    for p in calibration:
        t = trace(
            solver,
            p,
            iterations=iterations,
            steps=steps,
            fallback=fallback,
            with_baseline=False,
            every=calibration_every,
            record=False,
        )
        cal_traces.append(t["rows"])
    cal = calibrate(cal_traces)
    rows = main["rows"]
    checked = [r for r in rows if "error" in r]
    result: dict[str, Any] = {
        "problem": problem.name,
        "settings": {
            "iterations": iterations,
            "steps": steps,
            "dt_s": problem.dt,
            "quasi_static": bool(getattr(problem, "quasi_static", False)),
            "fallback_ratio": fallback,
            "fallback_solver": "L-BFGS (frontier.solvers.Fallback)",
            "tolerance_m": tolerance,
            "reference": reference_method(problem),
            "reference_tolerance_n": getattr(problem, "newton_tolerance", None),
        },
        "accuracy": accuracy(rows),
        "holds_fraction": float(np.mean([r["error"] <= tolerance for r in checked]))
        if tolerance and checked
        else None,
        "diverged": main["diverged"],
        "calibration": {
            **cal,
            "absolute_bound_mm": 1000.0 * cal["absolute_m"],
            "calibration_accuracy": accuracy([r for t in cal_traces for r in t]),
        },
        "coverage": coverage(rows, cal),
        "fallback": fallback_report(rows, main["signals"], period),
        "_trace": main,
    }
    for r in rows:
        if "error" in r:
            a, b = bound_of(r, cal)
            r["bound_absolute"], r["bound_per_residual"] = a, b
    if external:
        result["external"] = external_checks(
            problem, solver, iterations=iterations, fallback=fallback
        )
    result["seconds"] = time.perf_counter() - t0
    return result


def public(value: Any) -> Any:
    """``value`` without the ``_`` keys (arrays for files), with non-finite floats as None."""
    if isinstance(value, dict):
        return {str(k): public(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list | tuple):
        return [public(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.floating | np.integer):
        return public(value.item())
    return value
