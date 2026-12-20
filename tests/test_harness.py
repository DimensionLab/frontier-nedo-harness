# SPDX-License-Identifier: Apache-2.0
"""Harness scenarios, routing files, outputs, ParaView files and verification."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import torch
from frontier.solvers import State, Step, rollout, solve
from frontier_nedo import NeDO

from frontier_nedo_harness import PROBLEMS, HarnessProblem, load_routing, problem_from_routing
from frontier_nedo_harness.__main__ import load_solver, main
from frontier_nedo_harness.builder import HarnessBuilder, span_slack
from frontier_nedo_harness.check import check_case, converged_step, cycle_metrics
from frontier_nedo_harness.sections import bundle, hose
from frontier_nedo_harness.vtk import write_rollout_vtk

EXAMPLES = Path(__file__).parent.parent / "examples"
SCENARIOS = ["harness_route", "harness_door", "harness_seat", "hose_engine", "harness_insertion"]


def _at_rest(problem):
    s = problem.initial()
    return problem.signals(s.x, Step(s, s.x, problem.dt, 0.0))


def test_sections_match_published_ranges() -> None:
    assert bundle(0.005).ei == pytest.approx(6.1e-5, rel=0.01)  # 2 MPa effective modulus
    assert bundle(0.03).ei == pytest.approx(7.95e-2, rel=0.01)
    assert bundle(0.03).linear_density == pytest.approx(1.7, rel=0.05)
    h = hose(0.032, 0.004)
    assert h.ei == pytest.approx(0.28, rel=0.05)
    assert h.min_bend_radius == pytest.approx(0.16)


@pytest.mark.parametrize("name", SCENARIOS)
def test_scenarios_build_with_packaging_outputs(name: str) -> None:
    p = PROBLEMS[name]({}, torch.Generator().manual_seed(3))
    sig = _at_rest(p)
    for key in (
        "harness/min_clearance_mm",
        "harness/penetrations",
        "harness/min_bend_radius_mm",
        "harness/allowed_bend_radius_mm",
        "harness/min_bend_radius_ratio",
        "harness/length_m",
        "harness/max_axial_force_n",
    ):
        assert key in sig and math.isfinite(sig[key]), key
    assert sig["harness/penetrations"] == 0
    assert p.newton_reference
    assert p.meta["scenario"] == name


def test_door_reports_clip_reactions_and_moving_clearance() -> None:
    p = PROBLEMS["harness_door"]({"open_angle": 1.0}, torch.Generator().manual_seed(0))
    sig = _at_rest(p)
    assert "harness/min_clearance_moving_mm" in sig
    assert {"harness/clip_load_n/pillar_clip/0", "harness/clip_load_n/door_clip/0"} <= set(sig)
    # the clips turn the sagging bundle onto their axis, so they carry load from the start
    loads = [sig["harness/clip_load_n/pillar_clip/0"], sig["harness/clip_load_n/door_clip/0"]]
    assert sig["harness/max_clip_load_n"] == pytest.approx(max(loads))
    assert sig["harness/min_span_slack"] > 1.0


def test_span_slack_of_a_straight_and_a_sagging_span() -> None:
    from frontier_nedo_harness.builder import arc_path, vec

    values = []
    for slack in (1.0, 1.1):
        b = HarnessBuilder(0.01)
        path = arc_path(vec((0, 0, 0)), vec((0.5, 0, 0)), slack, vec((0, 0, -1)), 0.01)
        c = b.chain(path, bundle(0.01))
        b.connector(c, 0)
        b.connector(c, -1)
        _, _, info = b.build("cpu")
        assert info.spans.shape == (1, 2)  # between the inner pinned vertices
        values.append(float(span_slack(info, b.all_points())[0]))
    assert values[0] == pytest.approx(1.0, abs=1e-6)
    assert 1.08 < values[1] < 1.14


def test_routing_json_in_millimetres() -> None:
    spec = load_routing(EXAMPLES / "door_harness.json")
    p = problem_from_routing(spec)
    assert p.name == "door_harness"
    assert p.scene.vertex_count > 20
    assert p.harness is not None
    assert float(p.harness.radius.max()) == pytest.approx(0.006)  # 12 mm bundle
    assert p.steps == 240
    sig = _at_rest(p)
    assert sig["harness/allowed_bend_radius_mm"] == pytest.approx(72.0, rel=1e-4)
    assert sig["harness/length_m"] == pytest.approx(1.25 * 0.37, rel=0.02)
    # the door connector moves with the hinge
    targets = p.pinned_targets
    assert targets is not None
    assert not torch.allclose(targets(0.0), targets(1.0))


def test_routing_file_takes_the_cubic_barrier() -> None:
    from frontier.solvers import build_problem, registry

    from frontier_nedo_harness.scenarios import PROBLEMS

    if "harness/route" not in registry.problems():
        registry.register(registry.PROBLEMS, "harness", PROBLEMS)
    path = str(EXAMPLES / "door_harness.json")
    penalty = build_problem("harness/route", {"path": path})
    cubic = build_problem("harness/route", {"path": path, "contact": "cubic", "gap_ratio": 1})
    assert _at_rest(penalty)["harness/contact_barrier_mm"] == 0.0
    assert _at_rest(cubic)["harness/contact_barrier_mm"] == pytest.approx(6.0, rel=1e-3)


def test_routing_csv_with_breakout_and_clips() -> None:
    spec = load_routing(EXAMPLES / "underbody.json")
    assert [c["name"] for c in spec["cables"]] == ["trunk", "branch"]
    assert spec["cables"][1]["branch_of"] == "*"
    p = problem_from_routing(spec)
    info = p.harness
    assert info is not None
    assert info.cable_names == ["trunk", "branch"]
    assert len(info.clip_vertices) == 2
    assert int(p.scene.pinned.sum()) == 6  # three connectors
    # the branch starts on a trunk vertex
    assert info.chains[1][0] in info.chains[0]
    assert p.quasi_static


def test_routing_csv_alone(tmp_path: Path) -> None:
    csv = tmp_path / "route.csv"
    csv.write_text(
        "kind,name,x,y,z\npoint,a,0,0,0.3\npoint,a,0.5,0,0.25\npoint,a,1,0,0.3\n"
        "connector,a,0,0,0.3\nconnector,a,1,0,0.3\nclip,a,0.5,0,0.25\n"
    )
    p = problem_from_routing(load_routing(csv))
    assert p.name == "route"
    assert "harness/clip_load_n/clip0/0" in _at_rest(p)


def test_vtk_files_open_as_vtk_xml(tmp_path: Path) -> None:
    p = PROBLEMS["harness_door"]({"steps": 2}, torch.Generator().manual_seed(1))
    assert isinstance(p, HarnessProblem)
    s = p.initial()
    positions = [s.x, s.x + 0.001, s.x + 0.002]
    fields = [p.fields(x, Step(s, x, p.dt, 0.0)) for x in positions]
    pvd = write_rollout_vtk(p, positions, [0.0, 0.5, 1.0], tmp_path, "door", fields=fields)
    root = ET.parse(pvd).getroot()
    sets = root.findall("./Collection/DataSet")
    assert len(sets) == 3 * (1 + len(p.obstacles))
    cable = ET.parse(tmp_path / "door" / "cables_00001.vtp").getroot()
    piece = cable.find("./PolyData/Piece")
    assert piece is not None and int(piece.get("NumberOfPoints", 0)) == p.scene.vertex_count
    names = {a.get("Name") for a in cable.iter("DataArray")}
    assert {"radius", "displacement", "clip_load", "bend_radius_ratio", "TimeValue"} <= names

    # the door panel is drawn rotated at t = 1 s
    def first_point(file: str) -> list[float]:
        pts = ET.parse(tmp_path / "door" / file).getroot().find(".//Points/DataArray")
        assert pts is not None and pts.text is not None
        return [float(v) for v in pts.text.split()[:3]]

    assert first_point("door_panel_00000.vtp") != first_point("door_panel_00002.vtp")
    assert first_point("a_pillar_00000.vtp") == first_point("a_pillar_00002.vtp")


def test_cycle_metrics_over_a_cycle() -> None:
    signals = [
        {
            "harness/min_clearance_mm": c,
            "harness/min_clearance_moving_mm": m,
            "harness/min_bend_radius_ratio": r,
            "harness/max_clip_load_n": f,
            "harness/length_m": 0.5,
        }
        for c, m, r, f in [(3.0, 2.0, 1.4, 1.0), (-2.0, -0.5, 0.9, 5.0), (1.0, 0.5, 1.2, 2.0)]
    ]
    m = cycle_metrics(signals)
    assert m["harness/min_clearance_mm"] == -2.0
    assert m["harness/interference_steps"] == 1
    assert m["harness/moving_contact_events"] == 1
    assert m["harness/bend_violation_steps"] == 1
    assert m["harness/max_clip_load_n"] == 5.0
    assert m["harness/final_max_clip_load_n"] == 2.0


def test_converged_step_is_newton_and_converges() -> None:
    p = problem_from_routing(load_routing(EXAMPLES / "underbody.json"))
    s = p.initial()
    nxt, report = converged_step(p, State(s.x.double(), s.v.double() if s.v is not None else None))
    assert report.residual < 1e-5
    assert report.iterations < 60
    assert nxt.x.dtype == torch.float64


def test_check_case_reports_verification_and_outputs() -> None:
    p = PROBLEMS["harness_insertion"](
        {"diameter": 0.01, "spacing": 0.03, "period": 2.0}, torch.Generator().manual_seed(0)
    )
    torch.manual_seed(0)
    result = check_case(NeDO(width=16), p, iterations=4, steps=2, fallback=0.5, tolerance=1e-3)
    v = result["verify"]
    assert v["steps"] == 2
    assert {"p50", "p90", "max"} <= set(v["error"])
    assert 0.0 <= v["fallback_fraction"] <= 1.0
    assert result["max_penetrations"] == 0
    assert "harness/min_clearance_mm" in result["outputs"]
    assert set(result["outputs"]["harness/min_bend_radius_ratio"]) == {
        "learned",
        "converged",
        "difference",
    }


def test_command_line_run_and_checkpoint(tmp_path: Path) -> None:
    net = NeDO(width=16)
    ckpt = tmp_path / "best.pt"
    torch.save({"model": net.net.state_dict(), "card": {"model_params": net.config()}}, ckpt)
    loaded = load_solver(ckpt)
    assert loaded.config() == net.config()
    spec = json.loads((EXAMPLES / "door_harness.json").read_text())
    spec["simulation"]["steps"] = 2
    route = tmp_path / "door.json"
    route.write_text(json.dumps(spec))
    out = tmp_path / "out"
    assert (
        main(["run", str(route), "--checkpoint", str(ckpt), "--iterations", "3", "--out", str(out)])
        == 0
    )
    summary = json.loads((out / "door_harness.signals.json").read_text())
    assert summary["steps"] == 2
    assert len(summary["signals"]["harness/min_clearance_mm"]) == 3
    assert (out / "door_harness.pvd").exists()


def test_learned_rollout_runs() -> None:
    p = PROBLEMS["hose_engine"]({"steps": 2}, torch.Generator().manual_seed(0))
    t = rollout(p, lambda q, s: solve(NeDO(width=16), q, s, iterations=3), fields=True)
    assert len(t.signals) == 2 and not t.diverged
    assert "harness/min_span_slack" in t.signals[-1]


def test_cubic_contact_is_the_shifted_penalty_with_inertia_and_bending_stiffness() -> None:
    from frontier_nedo_harness.builder import cubic_contact
    from frontier_nedo_harness.scenarios import harness_route

    r, m, ei, seg, dt = 0.006, 0.002, 0.02, 0.015, 1 / 120
    radius, k = cubic_contact(r, m, ei, spacing=seg, dt=dt, gap_ratio=1.0)
    kappa = m / dt**2 + 19 * ei / seg**3
    assert radius == pytest.approx(2 * r)
    assert k == pytest.approx(kappa / (3 * r))
    # load steps: no inertia
    assert cubic_contact(r, m, ei, spacing=seg, dt=None)[1] == pytest.approx(
        19 * ei / seg**3 / (3 * r)
    )

    params = {"diameter": 0.012, "spacing": 0.015, "contact_stiffness": 1e7, "friction": 0.4}
    gen = torch.Generator().manual_seed(0)
    penalty = harness_route(dict(params), gen)
    cubic = harness_route({**params, "contact": "cubic"}, torch.Generator().manual_seed(0))
    pk = {t.name: (t.r, t.k) for t in penalty.terms if t.name.startswith("obstacle_contact")}
    ck = {t.name: (t.r, t.k) for t in cubic.terms if t.name.startswith("obstacle_contact")}
    assert pk.keys() == ck.keys()
    for name, (rp, kp) in pk.items():
        rc, kc = ck[name]
        assert rc == pytest.approx(2 * rp)
        # the barrier's largest curvature, 6 k r' at a touching centre, is far below the penalty's
        assert 6 * kc * rc < 0.2 * 6 * kp * rp
    # clearance is measured from the cable surface in both models; the barrier is reported
    from frontier_nedo_harness.builder import clearance

    state = cubic.initial()
    step = cubic.begin(state)
    barrier = cubic.signals(state.x, step)["harness/contact_barrier_mm"]
    widest = max(rc - rp for (rc, _), (rp, _) in zip(ck.values(), pk.values(), strict=True))
    assert barrier == pytest.approx(1000 * widest, rel=1e-5)
    assert penalty.signals(state.x, penalty.begin(state))["harness/contact_barrier_mm"] == 0.0
    for pt, ct in zip(
        [t for t in penalty.terms if t.name.startswith("obstacle_contact")],
        [t for t in cubic.terms if t.name.startswith("obstacle_contact")],
        strict=True,
    ):
        x = state.x
        ctx = penalty.context(penalty.begin(state))
        a, b = clearance(pt, x, ctx), clearance(ct, x, ctx)
        for kind in a:
            assert torch.allclose(a[kind], b[kind])
    with pytest.raises(ValueError, match="contact must be"):
        harness_route({**params, "contact": "soft"}, torch.Generator().manual_seed(0))
