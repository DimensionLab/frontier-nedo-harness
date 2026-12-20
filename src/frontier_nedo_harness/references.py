# SPDX-License-Identifier: Apache-2.0
"""External references for the harness rod model: closed-form or ODE solutions that do not
use the rod discretisation, the energy terms or the solvers of this package.

- :func:`heavy_elastica`: a cantilever bent by its own weight, large deflection,
  inextensible (the elastica of a heavy rod). ``EI theta'' = w (L - s) cos(theta)``,
  ``theta(0) = 0``, ``theta'(L) = 0``, solved by shooting on ``theta'(0)`` with RK4. In the
  small-load limit the tip deflection is ``w L^4 / (8 EI)``.
- :func:`catenary`: an inextensible chain of length ``S`` hanging between two pins at the
  same height ``D`` apart: ``S = 2 a sinh(D / 2a)``. A harness bundle approaches it when the
  bending length ``sqrt(EI / H)`` (``H`` the horizontal tension) is small against the span.

:func:`cantilever_problem` and :func:`catenary_problem` build the same setups with the
harness builder, so the rod model and the solvers are compared with them by
:func:`compare_shape`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from frontier.solvers import Problem, State

from .builder import HarnessBuilder, HarnessProblem, arc_path, assemble, resample, vec
from .sections import Section

G = 9.81


# --------------------------------------------------------------------------------------
# solutions


def _shoot(c: float, length: float, load: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """RK4 of ``theta'' = load (L - s) cos(theta)`` from ``theta = 0, theta' = c``; returns
    ``s`` and the state ``(theta, theta')`` along it."""
    h = length / n
    s = np.linspace(0.0, length, n + 1)
    y = np.zeros((n + 1, 2))
    y[0] = (0.0, c)

    def f(si: float, yi: np.ndarray) -> np.ndarray:
        return np.array([yi[1], load * (length - si) * math.cos(yi[0])])

    for i in range(n):
        si, yi = s[i], y[i]
        k1 = f(si, yi)
        k2 = f(si + h / 2, yi + h / 2 * k1)
        k3 = f(si + h / 2, yi + h / 2 * k2)
        k4 = f(si + h, yi + h * k3)
        y[i + 1] = yi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s, y


def heavy_elastica(
    length: float, weight: float, ei: float, n: int = 4000
) -> tuple[np.ndarray, np.ndarray]:
    """Centre line of a heavy cantilever clamped horizontally at the origin along +x, gravity
    along -z. ``weight`` in N/m. Returns arc length ``s`` (n+1,) and points (n+1, 3)."""
    load = weight / ei
    lo, hi = -load * length**2, 0.0  # theta'(L) < 0 at lo, > 0 at hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _, y = _shoot(mid, length, load, n)
        lo, hi = (mid, hi) if y[-1, 1] < 0 else (lo, mid)
    s, y = _shoot(0.5 * (lo + hi), length, load, n)
    theta = y[:, 0]
    h = length / n
    x = np.concatenate(([0.0], np.cumsum(0.5 * h * (np.cos(theta[1:]) + np.cos(theta[:-1])))))
    z = np.concatenate(([0.0], np.cumsum(0.5 * h * (np.sin(theta[1:]) + np.sin(theta[:-1])))))
    return s, np.stack((x, np.zeros_like(x), z), axis=1)


def catenary(span: float, length: float, n: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Chain of ``length`` between (0, 0, 0) and (span, 0, 0), gravity along -z. Returns arc
    length ``s`` (n+1,) and points (n+1, 3)."""
    if length <= span:
        raise ValueError("a catenary needs length > span")
    lo, hi = 1e-6 * span, 1e6 * span  # S(a) = 2 a sinh(D / 2a) falls with a
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if 2 * mid * math.sinh(span / (2 * mid)) > length else (lo, mid)
    a = math.sqrt(lo * hi)
    s = np.linspace(0.0, length, n + 1)
    u = s - length / 2
    x = a * np.arcsinh(u / a) + span / 2
    z = np.sqrt(a**2 + u**2) - a * math.cosh(span / (2 * a))
    return s, np.stack((x, np.zeros_like(x), z), axis=1)


# --------------------------------------------------------------------------------------
# the same setups as harness problems


def _assemble(name: str, b: HarnessBuilder, meta: dict[str, Any], dt: float) -> HarnessProblem:
    return assemble(
        name,
        b,
        [],
        dev="cpu",
        dt=dt,
        steps=1,
        k_clip=2.0e4,
        contact_stiffness=1.0e7,
        friction=0.0,
        quasi_static=True,
        self_contact=False,
        meta=meta,
    )


def cantilever_load(section: Section, length: float) -> float:
    """Dimensionless self-weight ``w L^3 / EI``."""
    return section.linear_density * G * length**3 / section.ei


def cantilever_length(section: Section, load: float) -> float:
    """Length at which the cantilever carries the dimensionless self-weight ``load``."""
    return (load * section.ei / (section.linear_density * G)) ** (1.0 / 3.0)


def cantilever_problem(
    section: Section, spacing: float, length: float, dt: float = 0.05, axial_ratio: float = 100.0
) -> HarnessProblem:
    """A straight rod along +x from the origin, clamped by a connector (two pinned
    vertices) at x = 0, free at x = ``length``, under gravity; quasi-static load steps of
    ``dt`` (gravity enters through the inertial target, so :func:`settle` repeats steps
    until the rod is at rest)."""
    b = HarnessBuilder(spacing, axial_ratio=axial_ratio)
    path = resample(torch.stack((vec((0.0, 0.0, 0.0)), vec((length, 0.0, 0.0)))), spacing)
    chain = b.chain(path, section, name="cantilever")
    b.connector(chain, 0)
    return _assemble("reference/heavy_cantilever", b, {"length": length}, dt)


def catenary_problem(
    section: Section,
    spacing: float,
    span: float,
    length: float,
    dt: float = 0.05,
    axial_ratio: float = 100.0,
) -> HarnessProblem:
    """A rod of ``length`` pinned (position only, no moment) at (0, 0, 0) and (span, 0, 0),
    starting on a parabola below the chord; quasi-static. ``axial_ratio`` is the solve-time
    axial stiffness over ``EI / l^2`` (:func:`.sections.model_axial_stiffness`); the harness
    scenarios use 100."""
    b = HarnessBuilder(spacing, axial_ratio=axial_ratio)
    a, c = vec((0.0, 0.0, 0.0)), vec((span, 0.0, 0.0))
    path = arc_path(a, c, length / span, vec((0.0, 0.0, -1.0)), spacing)
    chain = b.chain(path, section, name="chain")
    b.pins[chain[0]] = None
    b.pins[chain[-1]] = None
    return _assemble("reference/catenary", b, {"span": span, "length": length}, dt)


def settle(
    problem: HarnessProblem,
    stepper: Callable[[Problem, State], tuple[State, Any]],
    *,
    max_steps: int = 400,
    tolerance: float = 1e-7,
) -> tuple[State, int, float]:
    """Repeat quasi-static steps until no vertex moves more than ``tolerance`` (m) in a step.
    Returns the last state, the steps taken and the last largest move."""
    state = problem.initial()
    move = math.inf
    for k in range(max_steps):
        nxt, _ = stepper(problem, state)
        move = float((nxt.x.double() - state.x.double()).norm(dim=-1).max())
        state = nxt
        if not math.isfinite(move) or move < tolerance:
            return state, k + 1, move
    return state, max_steps, move


def compare_shape(
    x: torch.Tensor,
    s_ref: np.ndarray,
    p_ref: np.ndarray,
    *,
    offset: float = 0.0,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, float]:
    """Distance of each vertex of the chain ``x`` (in order) to the reference curve at the
    same arc length. ``offset`` is the arc length of the curve's start along the chain and
    ``origin`` its position (a clamp between two pinned vertices starts half a segment in).
    Returns the largest and RMS distance, the tip distance and the reference tip deflection
    (m)."""
    xs = x.detach().cpu().double().numpy()
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(xs, axis=0), axis=1))))
    keep = arc >= offset - 1e-12
    s = np.clip(arc[keep] - offset, 0.0, s_ref[-1])
    ref = np.stack([np.interp(s, s_ref, p_ref[:, k]) for k in range(3)], axis=1)
    ref = ref + np.asarray(origin)
    d = np.linalg.norm(xs[keep] - ref, axis=1)
    deflection = float(np.abs(p_ref[:, 2]).max())
    return {
        "stretch": float(arc[-1] / (s_ref[-1] + offset) - 1.0),
        "max_distance": float(d.max()),
        "rms_distance": float(np.sqrt(np.mean(d**2))),
        "tip_distance": float(d[-1]),
        "reference_deflection": deflection,
        "relative_max_distance": float(d.max() / deflection) if deflection > 0 else math.nan,
    }
