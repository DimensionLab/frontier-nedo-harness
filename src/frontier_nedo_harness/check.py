# SPDX-License-Identifier: Apache-2.0
"""Verify a learned solver on harness problems, with the outputs a packaging review reads.

:func:`check_case` runs, for one problem:

1. ``frontier.solvers.verify``: every step of the learned trajectory solved by the learned
   solver, the float64 reference (Newton's method with the exact Hessian, see
   :mod:`frontier_nedo.rod_newton`) and L-BFGS at the same iterations. Error quantiles (the
   uncertainty band), residual ratios, fallback rate, time per step.
2. A learned rollout and a converged rollout from the same start, reduced to cycle
   metrics (:func:`cycle_metrics`): minimum clearance to fixed and moving parts,
   penetrations, peak contact force, smallest bend radius against the allowed one, clip and
   tie reactions, axial force and strain, cable length and slack. Both are listed side by
   side, so a report says which outputs agree.
3. Optionally :func:`equal_accuracy`: the L-BFGS budget that reaches the learned solver's
   step error, and the time per step of both at that accuracy.

Error is the largest vertex distance to the reference after one step (m).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from frontier.solvers import Fallback, Problem, Solver, State, baseline, reference, rollout, solve
from frontier.solvers import Problem as BaseProblem
from frontier.solvers import verify as sdk_verify
from frontier.solvers.run import Trajectory
from frontier.solvers.verify import quantiles

INTERFERENCE_DEPTH_MM = 1.0  # surface overlap counted as interference, beyond contact compliance


def reference_method(problem: Problem) -> str:
    """Which reference ``frontier.solvers.reference`` uses for this problem."""
    hook = "converge" in vars(BaseProblem)
    return "newton" if hook and getattr(problem, "newton_reference", False) else "lbfgs"


def converged_step(problem: Problem, state: State) -> tuple[State, Any]:
    """One converged float64 step. Newton's method on harness problems, also with an SDK
    that has no ``Problem.converge`` hook yet."""
    if reference_method(problem) == "newton" or not getattr(problem, "newton_reference", False):
        return reference(problem, state)
    from frontier.solvers.problem import precise
    from frontier.solvers.run import Report

    t0 = time.perf_counter()
    state = State(
        precise(state.x), None if state.v is None else precise(state.v), state.t, state.index
    )
    step = problem.begin(state)
    problem.moved(step.start, step)
    r0 = float(problem.gradient(step.start, step).norm())
    out = problem.converge(step.start, step, max_iter=100, tolerance=1e-7 * r0)  # type: ignore[attr-defined]
    assert out is not None
    x, used, trace = out
    residual = float(problem.gradient(x, step).norm())
    nxt = problem.end(step, x)
    return nxt, Report(
        used, r0, residual, float(problem.energy(x, step)), time.perf_counter() - t0, 0.0, 0, trace
    )


def learned_stepper(
    solver: Solver, iterations: int, fallback: Fallback | None = None
) -> Callable[[Problem, State], tuple[State, Any]]:
    return lambda p, s: solve(solver, p, s, iterations=iterations, fallback=fallback)


def cycle_metrics(
    signals: Sequence[dict[str, float]],
    times: Sequence[float] | None = None,
    fields: Sequence[dict[str, torch.Tensor]] | None = None,
    positions: Sequence[torch.Tensor] | None = None,
) -> dict[str, float]:
    """Packaging numbers over a rollout: extremes over the cycle, final values, events."""
    if not signals:
        return {}
    keys = sorted({k for s in signals for k in s if k.startswith("harness/")})
    sig = {k: np.asarray([s.get(k, math.nan) for s in signals], dtype=np.float64) for k in keys}
    out: dict[str, float] = {}
    lowest = (
        "harness/min_clearance_mm",
        "harness/min_clearance_moving_mm",
        "harness/min_bend_radius_mm",
        "harness/min_bend_radius_ratio",
        "harness/min_span_slack",
    )
    for k, v in sig.items():
        if k in lowest:
            out[k] = float(np.nanmin(v))
        elif k == "harness/length_m":
            out["harness/max_length_m"] = float(np.nanmax(v))
            out["harness/min_length_m"] = float(np.nanmin(v))
        elif k != "harness/allowed_bend_radius_mm":
            out[k.replace("harness/", "harness/peak_", 1) if "/max_" not in k else k] = float(
                np.nanmax(v)
            )
        out[k.replace("harness/", "harness/final_", 1)] = float(v[-1])
    if "harness/allowed_bend_radius_mm" in sig:
        out["harness/allowed_bend_radius_mm"] = float(sig["harness/allowed_bend_radius_mm"][0])
    if "harness/min_clearance_mm" in sig:
        out["harness/interference_steps"] = float(
            (sig["harness/min_clearance_mm"] < -INTERFERENCE_DEPTH_MM).sum()
        )
    if "harness/min_clearance_moving_mm" in sig:
        touching = sig["harness/min_clearance_moving_mm"] < 0
        out["harness/moving_contact_events"] = float(
            np.count_nonzero(touching[1:] & ~touching[:-1]) + int(touching[0])
        )
    if "harness/min_bend_radius_ratio" in sig:
        out["harness/bend_violation_steps"] = float(
            (sig["harness/min_bend_radius_ratio"] < 1).sum()
        )
    if fields and positions is not None and times is not None:
        force = [f.get("obstacle_contact_force") for f in fields]
        if all(f is not None for f in force):
            f = torch.stack([t for t in force if t is not None]).numpy()
            flat = np.unravel_index(int(f.argmax()), f.shape)
            step, vertex = int(flat[0]), int(flat[1])
            if f[step, vertex] > 0:
                pos = positions[step + 1][vertex]  # positions include the start state
                out.update(
                    {
                        "harness/peak_contact_vertex_force_n": float(f[step, vertex]),
                        "harness/peak_contact_x_m": float(pos[0]),
                        "harness/peak_contact_y_m": float(pos[1]),
                        "harness/peak_contact_z_m": float(pos[2]),
                        "harness/peak_contact_time_s": float(times[step]),
                    }
                )
    return out


def times_of(problem: Problem, trajectory: Trajectory) -> list[float]:
    return [problem.dt * (k + 1) for k in range(len(trajectory.reports))]


def compare(learned: dict[str, float], converged: dict[str, float]) -> dict[str, dict[str, float]]:
    """Learned and converged value of every packaging output, with the difference."""
    out = {}
    for k in sorted(set(learned) & set(converged)):
        a, b = learned[k], converged[k]
        out[k] = {"learned": a, "converged": b, "difference": a - b}
    return out


def equal_accuracy(
    solver: Solver,
    problem: Problem,
    *,
    iterations: int,
    steps: int,
    every: int = 10,
    budgets: Sequence[int] = (10, 20, 40, 80, 160, 320),
    quantile: str = "p90",
) -> dict[str, Any]:
    """L-BFGS budget that matches the learned solver's step error, and the time of both.

    From every ``every``-th state of the learned trajectory, each step is solved by the
    learned solver, by the reference and by L-BFGS with each budget. The matching budget is
    the smallest whose error ``quantile`` is at most the learned one.
    """
    state = problem.initial()
    learned_err, learned_time = [], []
    base: dict[int, dict[str, list[float]]] = {b: {"error": [], "seconds": []} for b in budgets}
    for k in range(steps):
        ref = converged_step(problem, state)[0] if k % every == 0 else None
        nxt, report = solve(solver, problem, state, iterations=iterations)
        if ref is not None:
            learned_err.append(float((nxt.x.double() - ref.x.double()).norm(dim=-1).max()))
            learned_time.append(report.seconds)
            for b in budgets:
                out, br = baseline(problem, state, iterations=b)
                base[b]["error"].append(float((out.x.double() - ref.x.double()).norm(dim=-1).max()))
                base[b]["seconds"].append(br.seconds)
        if problem.diverged(nxt.x):
            break
        state = nxt
    target = quantiles(learned_err).get(quantile, math.nan)
    table = {
        b: {
            "error": quantiles(v["error"]),
            "seconds_per_step": float(np.mean(v["seconds"])) if v["seconds"] else math.nan,
        }
        for b, v in base.items()
    }
    match = next((b for b in budgets if table[b]["error"].get(quantile, math.inf) <= target), None)
    learned_s = float(np.mean(learned_time)) if learned_time else math.nan
    return {
        "samples": len(learned_err),
        "learned": {
            "iterations": iterations,
            "error": quantiles(learned_err),
            "seconds_per_step": learned_s,
        },
        "lbfgs": {str(b): v for b, v in table.items()},
        "matching_lbfgs_iterations": match,
        "speedup_at_equal_accuracy": (
            table[match]["seconds_per_step"] / learned_s if match is not None else math.nan
        ),
    }


def check_case(
    solver: Solver,
    problem: Problem,
    *,
    iterations: int,
    steps: int | None = None,
    fallback: float | None = None,
    tolerance: float | None = None,
    speed: bool = False,
    every: int = 10,
) -> dict[str, Any]:
    """Verification, packaging outputs of a learned and a converged rollout, and optionally
    the equal-accuracy speed comparison (see the module docstring)."""
    steps = problem.steps if steps is None else steps
    fb = Fallback(ratio=fallback) if fallback is not None else None
    t0 = time.perf_counter()
    verified = sdk_verify(
        solver, problem, iterations=iterations, steps=steps, fallback=fb, tolerance=tolerance
    )
    learned = rollout(problem, learned_stepper(solver, iterations, fb), steps=steps, fields=True)
    converged = rollout(problem, converged_step, steps=steps, fields=True)
    m_learned = cycle_metrics(
        learned.signals, times_of(problem, learned), learned.fields, learned.positions
    )
    m_converged = cycle_metrics(
        converged.signals, times_of(problem, converged), converged.fields, converged.positions
    )
    summary = verified["summary"]
    penetrations = max((s.get("harness/penetrations", 0.0) for s in learned.signals), default=0.0)
    result: dict[str, Any] = {
        "problem": problem.name,
        "reference": reference_method(problem),
        "verify": summary,
        "max_penetrations": penetrations,
        "min_clearance_mm": m_learned.get("harness/min_clearance_mm"),
        "diverged": learned.diverged,
        "outputs": compare(m_learned, m_converged),
        "seconds": time.perf_counter() - t0,
    }
    if speed:
        result["equal_accuracy"] = equal_accuracy(
            solver, problem, iterations=iterations, steps=steps, every=every
        )
    return result
