# SPDX-License-Identifier: Apache-2.0
"""External references and the verification package."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch
from frontier_nedo import NeDO

from frontier_nedo_harness import PROBLEMS
from frontier_nedo_harness.check import converged_step
from frontier_nedo_harness.references import (
    G,
    cantilever_length,
    cantilever_problem,
    catenary,
    catenary_problem,
    compare_shape,
    heavy_elastica,
    settle,
)
from frontier_nedo_harness.sections import bundle, hose
from frontier_nedo_harness.verification import (
    calibrate,
    conformal_quantile,
    coverage,
    fallback_report,
    lineage,
    trunk_section,
    verify_case,
)


def test_heavy_elastica_meets_the_small_deflection_limit() -> None:
    s, p = heavy_elastica(1.0, 1e-3, 1.0)
    assert s[-1] == pytest.approx(1.0)
    assert -p[-1, 2] == pytest.approx(1e-3 / 8, rel=1e-4)  # w L^4 / (8 EI)
    # large deflection: the tip moves in and down, the arc length is kept
    s, p = heavy_elastica(1.0, 6.0, 1.0)
    assert float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) == pytest.approx(1.0, rel=1e-6)
    assert p[-1, 0] < 0.95 and -p[-1, 2] < 6.0 / 8


def test_catenary_has_its_length_and_ends() -> None:
    s, p = catenary(1.8, 2.0)
    assert float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) == pytest.approx(2.0, rel=1e-6)
    assert p[0] == pytest.approx([0, 0, 0], abs=1e-9)
    assert p[-1] == pytest.approx([1.8, 0, 0], abs=1e-9)
    assert p[len(p) // 2, 2] < -0.3


def test_rod_model_matches_the_heavy_elastica() -> None:
    sec = bundle(0.012)
    length = cantilever_length(sec, 6.0)
    assert sec.linear_density * G * length**3 / sec.ei == pytest.approx(6.0)
    problem = cantilever_problem(sec, 0.015, length, dt=1.0)
    state, steps, move = settle(problem, converged_step, max_steps=50)
    assert move < 1e-7
    x0 = problem.initial().x.double()
    clamp = float((x0[1] - x0[0]).norm())
    s, p = heavy_elastica(length - clamp / 2, sec.linear_density * G, sec.ei)
    cmp = compare_shape(state.x, s, p, offset=clamp / 2, origin=(clamp / 2, 0.0, 0.0))
    assert cmp["reference_deflection"] > 0.05
    assert cmp["relative_max_distance"] < 0.02


def test_rod_model_approaches_the_catenary_for_a_thin_bundle() -> None:
    sec = bundle(0.005)
    s, p = catenary(1.8, 2.0)
    # with the physical axial stiffness the bundle hangs as a catenary
    stiff = catenary_problem(sec, 0.02, 1.8, 2.0, dt=1.0, axial_ratio=1e5)
    state, _, move = settle(stiff, converged_step, max_steps=50)
    assert move < 1e-7
    cmp = compare_shape(state.x, s, p)
    assert cmp["relative_max_distance"] < 0.01 and abs(cmp["stretch"]) < 1e-3
    # the solve-time axial stiffness of the scenarios (100 EI / l^2) lets it stretch
    soft = catenary_problem(sec, 0.02, 1.8, 2.0, dt=1.0)
    state, _, _ = settle(soft, converged_step, max_steps=50)
    assert compare_shape(state.x, s, p)["stretch"] > 0.01


def test_trunk_section_reads_back_the_built_section() -> None:
    gen = torch.Generator().manual_seed(0)
    problem = PROBLEMS["hose_engine"](
        {"outer_diameter": 0.032, "wall": 0.004, "modulus": 8e6, "spacing": 0.02}, gen
    )
    sec, spacing = trunk_section(problem)
    ref = hose(0.032, 0.004, modulus=8e6)
    assert sec.ei == pytest.approx(ref.ei, rel=1e-5)
    assert sec.linear_density == pytest.approx(ref.linear_density, rel=1e-3)
    assert sec.diameter == pytest.approx(0.032, rel=1e-6)
    assert sec.min_bend_radius == pytest.approx(ref.min_bend_radius, rel=1e-5)
    assert spacing == pytest.approx(0.02, rel=0.1)


def test_conformal_quantile_and_coverage() -> None:
    scores = list(np.linspace(0.1, 1.0, 10))
    # ceil(11 * 0.9) = 10th smallest
    assert conformal_quantile(scores, 0.1) == pytest.approx(1.0)
    assert math.isinf(conformal_quantile(scores[:5], 0.1))
    rows = [{"error": e, "residual": 1.0, "fell_back": False} for e in scores]
    cal = calibrate([rows[:5], rows[5:]], 0.2)  # ceil(11 * 0.8) = 9th
    assert cal["absolute_m"] == pytest.approx(0.9)
    cov = coverage(rows, cal)
    assert cov["absolute_coverage"] == pytest.approx(0.9)
    assert cov["per_residual_coverage"] == pytest.approx(0.9)


def test_fallback_report_finds_runs() -> None:
    flags = [False, True, True, False, True]
    rows = [{"t": 0.1 * (i + 1), "fell_back": f, "residual0": 1.0 + f} for i, f in enumerate(flags)]
    signals = [{}] + [{"harness/contact_force_n": 1.0 if f else 0.0} for f in flags]
    rep = fallback_report(rows, signals, period=1.0)
    assert rep["fallback_steps"] == 3
    assert [s["steps"] for s in rep["spans"]] == [2, 1]
    assert rep["rate_in_contact"] == 1.0 and rep["rate_out_of_contact"] == 0.0


def test_verify_case_and_lineage(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(1)
    params = {"diameter": 0.01, "spacing": 0.02, "steps": 3}
    problem = PROBLEMS["harness_seat"](params, gen)
    cal = [PROBLEMS["harness_seat"]({"steps": 3}, torch.Generator().manual_seed(2))]
    solver = NeDO()
    result = verify_case(
        solver,
        problem,
        cal,
        iterations=3,
        steps=3,
        fallback=0.5,
        tolerance=1e-3,
        external=False,
    )
    assert result["settings"]["reference"] == "newton"
    assert result["accuracy"]["checked_steps"] == 3
    assert "error_to_reference_mm" in result["_trace"]["fields"][1]
    assert result["calibration"]["trajectories"] == 1
    ckpt = tmp_path / "best.pt"
    torch.save({"model": solver.state_dict(), "card": {"step": 7}, "format": 3}, ckpt)
    lin = lineage(ckpt)
    assert lin["training_step"] == 7 and len(lin["sha256"]) == 64 and lin["parameters"] > 0
    json.dumps(lin)


def test_package_command_writes_files(tmp_path: Path) -> None:
    from frontier_nedo_harness.__main__ import main

    ckpt = tmp_path / "best.pt"
    torch.save({"model": NeDO().state_dict(), "card": {}, "format": 3}, ckpt)
    out = tmp_path / "pkg"
    code = main(
        [
            "package",
            "--checkpoint",
            str(ckpt),
            "--case",
            "seat-track-slide",
            "--steps",
            "2",
            "--draws",
            "1",
            "--no-external",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    index = json.loads((out / "package-all.json").read_text())
    assert "seat-track-slide" in index["cases"]
    case = json.loads((out / "seat-track-slide" / "verify.json").read_text())
    assert case["case"]["scenario"] == "harness/harness_seat"
    root = ET.parse(out / "seat-track-slide" / "rollout.pvd").getroot()
    assert root.attrib["type"] == "Collection"
    first = out / "seat-track-slide" / "rollout" / "cables_00001.vtp"
    assert "error_to_reference_mm" in first.read_text()
