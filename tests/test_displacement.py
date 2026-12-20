# SPDX-License-Identifier: Apache-2.0
"""The harness route in the displacement form. Every term of a harness is a frontier-nedo
term that reads displacements, so the whole problem gains: same float64 step, each term's
float32 gradient within twice its storage limit, and a lower float32 floor."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from frontier.solvers import build_problem, registry
from frontier_nedo import Problem
from frontier_nedo.energy import reads_displacements
from frontier_nedo.precision import converged, floor, term_errors

from frontier_nedo_harness import PROBLEMS

registry.register(registry.PROBLEMS, "harness", PROBLEMS)

ROUTE: dict[str, Any] = {
    "diameter": 0.012,
    "modulus": 2.0e6,
    "spacing": 0.015,
    "slack": 1.04,
    "clip1": 0.33,
    "clip2": 0.62,
    "droop": 0.4,
    "breakout": 0.82,
    "contact_stiffness": 1.0e7,
    "clip_stiffness": 2.0e4,
    "steps": 1,
}


def build(displacement: bool, friction: float) -> Problem:
    params = {**ROUTE, "friction": friction, "displacement": displacement}
    return build_problem(  # type: ignore[return-value]
        "harness/harness_route", params, torch.Generator().manual_seed(0)
    )


@pytest.fixture(scope="module")
def pair():
    torch.set_num_threads(2)
    # without friction: lagged friction data depend on the iterates a solve visits
    absolute, shifted = build(False, 0.0), build(True, 0.0)
    return absolute, shifted, converged(absolute), converged(shifted)


def test_every_harness_term_reads_displacements() -> None:
    p = build(True, 0.4)
    assert p.displacement
    assert all(reads_displacements(t) for t in p.terms), [type(t).__name__ for t in p.terms]


def test_float64_step_is_the_same_in_both_forms(pair) -> None:
    absolute, shifted, ca, cd = pair
    moved = float((ca.x - absolute.scene.rest.double()).norm(dim=-1).max())
    assert moved > 1e-4
    assert cd.r0 == pytest.approx(ca.r0, rel=1e-9)
    assert float((ca.x - shifted.positions(cd.x)).norm(dim=-1).max()) <= 1e-8 * moved


def test_terms_are_within_twice_their_float32_storage_limit(pair) -> None:
    _, shifted, _, cd = pair
    for r in term_errors(shifted, cd):
        assert r["error"] <= 2.0 * r["storage"] + 1e-6 * r["r0"], r


def test_the_float32_floor_drops(pair) -> None:
    absolute, shifted, ca, cd = pair
    assert floor(shifted, cd) < floor(absolute, ca)
