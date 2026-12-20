# SPDX-License-Identifier: Apache-2.0
"""Harness scenarios: the ``harness`` collection of ``frontier.problems``.

Five parametric layouts cover routing (sag between clips, a breakout, ties), assembly (a
connector pushed through a bracket slot) and three operating motions (door hinge sweep,
seat-track slide, engine roll on its mounts). ``route`` builds a problem from a routing file
(:mod:`frontier_nedo_harness.routing`). Parameters not given are drawn at random in the
trained ranges, so the same factories serve training and evaluation.

Coordinates: metres, z up, gravity -z. The geometry is generic packaging space, not a
vehicle.
"""

from __future__ import annotations

import math
from typing import Any, TypedDict

import torch
from frontier_nedo.motion import RigidMotion, cycle, hinge, slide
from frontier_nedo.scenarios import Collection, device_of, pick

from .builder import HarnessBuilder, HarnessProblem, arc_path, assemble, box, capsule, plane, vec
from .sections import bundle, hose

PROBLEMS = Collection()
register = PROBLEMS.register


class _Common(TypedDict):
    k_clip: float
    contact_stiffness: float
    friction: float
    contact: str
    gap_ratio: float
    contact_stiffness_scale: float


def _common(params: dict[str, Any], gen: torch.Generator) -> _Common:
    """Clip, contact and friction parameters shared by every harness scenario.

    ``contact: cubic`` replaces the fixed-stiffness obstacle penalty by Ando's cubic barrier
    (see :func:`.builder.contact_terms`): ``gap_ratio`` sets its width in cable radii (default
    1) and ``contact_stiffness_scale`` scales its stiffness (default 1); ``contact_stiffness``
    is then not used for the obstacles.
    """
    return {
        "k_clip": pick(params, "clip_stiffness", gen, 1e4, 4e4),
        "contact_stiffness": pick(params, "contact_stiffness", gen, 3e6, 3e7, log=True),
        "friction": pick(params, "friction", gen, 0.2, 0.6),
        "contact": str(params.get("contact", "penalty")),
        "gap_ratio": float(params.get("gap_ratio", 1.0)),
        "contact_stiffness_scale": float(params.get("contact_stiffness_scale", 1.0)),
    }


def _steps(params: dict[str, Any], period: float, dt: float) -> int:
    return int(params.get("steps", round(period / dt)))


@register(
    "harness_route",
    "A branched wire harness sags between connectors and clips past a cross-member and bracket",
)
def harness_route(params: dict[str, Any], gen: torch.Generator) -> HarnessProblem:
    """Branched wiring harness on a body rail: clips, a taped breakout and a tied bundle.

    Trunk from connector A along a body rail through two clips to connector C, a branch
    from a taped breakout to connector B, and a thin bundle tied to the trunk.

    Parameters: ``diameter`` (trunk, m), ``slack`` (cable length over clip distance per
    span), ``clip1``/``clip2`` (clip x positions, m), ``breakout`` (x of the branch point),
    ``droop`` (angle of the initial bulge from horizontal, rad; the cable starts bulged and
    settles), ``modulus`` (effective bundle modulus, Pa). ``quasi_static`` makes each step a
    load step.
    """
    d = pick(params, "diameter", gen, 0.008, 0.02)
    modulus = pick(params, "modulus", gen, 1e6, 5e6, log=True)
    trunk = bundle(d, effective_modulus=modulus)
    branch = bundle(0.6 * d, effective_modulus=modulus)
    thin = bundle(0.006, effective_modulus=modulus)
    spacing = pick(params, "spacing", gen, 0.012, 0.02)
    slack = pick(params, "slack", gen, 1.01, 1.08)
    c1 = pick(params, "clip1", gen, 0.25, 0.4)
    c2 = pick(params, "clip2", gen, 0.55, 0.7)
    droop = pick(params, "droop", gen, -0.3, 1.2)
    bulge = vec((0.0, math.cos(droop), -math.sin(droop)))
    z = 0.30
    stops = [vec((0.0, 0.0, z)), vec((c1, 0.0, z)), vec((c2, 0.0, z)), vec((1.0, 0.0, z))]
    b = HarnessBuilder(spacing)
    path = [arc_path(stops[0], stops[1], slack, bulge, spacing)]
    for p, q in zip(stops[1:-1], stops[2:], strict=True):
        path.append(arc_path(p, q, slack, bulge, spacing)[1:])
    t = b.chain(torch.cat(path), trunk, name="trunk")
    b.connector(t, 0)
    b.connector(t, -1)
    pts = b.all_points()
    for stop in stops[1:-1]:
        b.clip("rail_clips", t[int((pts[t] - stop).norm(dim=-1).argmin())])
    bx = pick(params, "breakout", gen, 0.75, 0.9)
    start = b.nearest(t, vec((bx, 0.0, z)))
    end_b = vec((bx + 0.05, 0.22, 0.12))
    br = b.chain(
        arc_path(pts[start], end_b, slack + 0.04, vec((0.0, 0.3, -1.0)), spacing),
        branch,
        start=start,
        parent=t,
        name="branch",
    )
    b.connector(br, -1)
    # thin bundle 25 mm beside the trunk over the first span, tied twice
    side = vec((0.0, 0.025, 0.0))
    th = b.chain(
        arc_path(stops[0] + side, stops[1] + side, slack, bulge, spacing), thin, name="thin"
    )
    b.connector(th, 0)
    b.connector(th, -1)
    allp = b.all_points()
    for frac in (0.33, 0.66):
        tv = th[int(frac * (len(th) - 1))]
        b.tie(tv, b.nearest(t, allp[tv] - side))
    dev = device_of(params)
    obstacles = [
        plane("floor_pan", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), dev),
        plane("body_side", (0.0, -0.03, 0.0), (0.0, 1.0, 0.0), dev),
        capsule(
            "cross_member",
            (0.5 * (c1 + c2), -0.03, z - 0.06),
            (0.5 * (c1 + c2), 0.3, z - 0.06),
            0.02,
            dev,
        ),
        box("bracket", (bx + 0.1, 0.12, 0.2), (0.03, 0.03, 0.06), dev),
    ]
    return assemble(
        "harness_route",
        b,
        obstacles,
        dev=dev,
        dt=float(params.get("dt", 1 / 120)),
        steps=int(params.get("steps", 240)),
        quasi_static=bool(params.get("quasi_static", False)),
        meta={"description": "branched harness between clips"},
        **_common(params, gen),
    )


@register("harness_door", "A harness through the door hinge gap while the door opens and closes")
def harness_door(params: dict[str, Any], gen: torch.Generator) -> HarnessProblem:
    """Door harness across the hinge while the door opens and closes.

    Body-side connector on the A-pillar, door-side connector on the door inner panel; the
    door rotates about a vertical hinge axis to ``open_angle`` (rad) and back in one cycle.

    Parameters: ``diameter``, ``slack`` (length over the closed-door distance),
    ``open_angle``, ``period`` (s), ``door_clip`` (distance of the door clip from the hinge).
    """
    d = pick(params, "diameter", gen, 0.008, 0.016)
    sec = bundle(d, effective_modulus=pick(params, "modulus", gen, 1e6, 5e6, log=True))
    spacing = pick(params, "spacing", gen, 0.01, 0.016)
    slack = pick(params, "slack", gen, 1.15, 1.4)
    opening = pick(params, "open_angle", gen, 0.8, 1.25)
    period = pick(params, "period", gen, 1.5, 3.0)
    dt = float(params.get("dt", 1 / 120))
    door = hinge((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), lambda t: opening * cycle(period)(t))
    z = 0.6
    clip_x = pick(params, "door_clip", gen, 0.1, 0.16)
    a, q = vec((-0.16, 0.02, z)), vec((clip_x + 0.08, 0.02, z))
    b = HarnessBuilder(spacing)
    c = b.chain(arc_path(a, q, slack, vec((0.0, 0.0, -1.0)), spacing), sec, name="door_bundle")
    b.connector(c, 0)
    b.connector(c, -1, door)
    b.clip("pillar_clip", b.nearest(c, vec((-0.1, 0.02, z))), (1.0, 0.0, 0.0))
    b.clip("door_clip", b.nearest(c, vec((clip_x, 0.02, z))), (1.0, 0.0, 0.0), door)
    dev = device_of(params)
    obstacles = [
        box("a_pillar", (-0.12, 0.06, z), (0.11, 0.02, 0.3), dev),
        capsule("hinge_pin", (0.0, -0.03, z - 0.2), (0.0, -0.03, z + 0.2), 0.015, dev),
        box("door_panel", (0.32, 0.055, z), (0.3, 0.012, 0.3), dev, door),
        box("door_check", (0.06, -0.02, z - 0.05), (0.04, 0.012, 0.015), dev, door),
    ]
    return assemble(
        "harness_door",
        b,
        obstacles,
        dev=dev,
        dt=dt,
        steps=_steps(params, period, dt),
        meta={"description": "door hinge sweep", "period": period, "open_angle": opening},
        **_common(params, gen),
    )


@register("harness_seat", "A service loop under a seat that slides fore and aft on its track")
def harness_seat(params: dict[str, Any], gen: torch.Generator) -> HarnessProblem:
    """Seat harness from the floor to a seat that slides on its track.

    Floor connector to a connector under the seat frame; the seat travels ``travel`` (m)
    forward, back past the start, and returns over one ``period`` (s).

    Parameters: ``diameter``, ``length`` (cable length, m), ``travel``, ``period``.
    """
    d = pick(params, "diameter", gen, 0.006, 0.012)
    sec = bundle(d, effective_modulus=pick(params, "modulus", gen, 1e6, 5e6, log=True))
    spacing = pick(params, "spacing", gen, 0.012, 0.018)
    travel = pick(params, "travel", gen, 0.08, 0.14)
    period = pick(params, "period", gen, 2.0, 4.0)
    dt = float(params.get("dt", 1 / 120))

    def position(t: float) -> float:
        return travel * math.sin(2.0 * math.pi * min(max(t / period, 0.0), 1.0))

    seat = slide((1.0, 0.0, 0.0), position)
    # the loop starts lying on the floor ahead of the seat connector and turns up to it
    a, m, q = vec((0.0, 0.0, 0.02)), vec((0.3, 0.0, 0.02)), vec((0.25, 0.0, 0.16))
    length = pick(params, "length", gen, 0.5, 0.65)
    slack = (length - float((m - a).norm())) / float((q - m).norm())
    b = HarnessBuilder(spacing)
    floor_run = arc_path(a, m, 1.0, vec((0.0, 0.0, 1.0)), spacing)
    turn = arc_path(m, q, slack, vec((1.0, 0.0, 0.0)), spacing)
    c = b.chain(torch.cat((floor_run, turn[1:])), sec, name="seat_loop")
    b.connector(c, 0)
    b.connector(c, -1, seat)
    dev = device_of(params)
    obstacles = [
        plane("floor", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), dev),
        box("seat_rail", (0.2, -0.09, 0.02), (0.4, 0.015, 0.02), dev),
        box("seat_frame", (0.33, 0.0, 0.2), (0.15, 0.2, 0.02), dev, seat),
        box("seat_crossbar", (0.45, 0.0, 0.12), (0.015, 0.2, 0.06), dev, seat),
    ]
    return assemble(
        "harness_seat",
        b,
        obstacles,
        dev=dev,
        dt=dt,
        steps=_steps(params, period, dt),
        meta={"description": "seat-track slide", "period": period, "travel": travel},
        **_common(params, gen),
    )


@register("hose_engine", "A moulded coolant hose between a rolling engine and the radiator")
def hose_engine(params: dict[str, Any], gen: torch.Generator) -> HarnessProblem:
    """Coolant hose from a rolling engine to the radiator.

    Engine outlet to radiator inlet; the engine rolls by ``roll`` (rad) about a lateral
    axis and back (one oscillation per ``period``). The hose keeps its moulded shape at rest.

    Parameters: ``outer_diameter``, ``wall``, ``modulus`` (wall, Pa), ``slack``, ``roll``.
    """
    od = pick(params, "outer_diameter", gen, 0.02, 0.04)
    sec = hose(
        od,
        pick(params, "wall", gen, 0.0035, 0.005),
        modulus=pick(params, "modulus", gen, 5e6, 2e7, log=True),
    )
    spacing = pick(params, "spacing", gen, 0.015, 0.025)
    roll = pick(params, "roll", gen, 0.05, 0.14)
    period = pick(params, "period", gen, 1.0, 2.0)
    dt = float(params.get("dt", 1 / 120))
    engine = hinge(
        (0.0, 0.0, 0.3),
        (0.0, 1.0, 0.0),
        lambda t: roll * math.sin(2 * math.pi * min(max(t / period, 0.0), 1.0)),
    )
    a, q = vec((0.28, 0.1, 0.45)), vec((0.7, 0.05, 0.55))
    b = HarnessBuilder(spacing)
    path = arc_path(a, q, pick(params, "slack", gen, 1.08, 1.25), vec((0.0, 0.0, -1.0)), spacing)
    c = b.chain(path, sec, moulded=True, name="coolant_hose")
    b.connector(c, 0, engine)
    b.connector(c, -1)
    dev = device_of(params)
    obstacles = [
        box("engine_block", (0.0, 0.0, 0.35), (0.25, 0.3, 0.2), dev, engine),
        capsule("cross_member", (0.5, -0.3, 0.33), (0.5, 0.3, 0.33), 0.025, dev),
        box("radiator", (0.75, 0.0, 0.45), (0.025, 0.3, 0.25), dev),
    ]
    return assemble(
        "hose_engine",
        b,
        obstacles,
        dev=dev,
        dt=dt,
        steps=_steps(params, period, dt),
        self_contact=False,
        meta={"description": "engine roll", "period": period, "roll": roll},
        **_common(params, gen),
    )


@register("harness_insertion", "Assembly: a connector is pushed through a bracket slot")
def harness_insertion(params: dict[str, Any], gen: torch.Generator) -> HarnessProblem:
    """Connector carried through a bracket slot to its mating position.

    One end is clipped to the body; an assembler carries the other connector along a path
    through a slot in a bracket plate to its mating position over ``period`` (s).

    Parameters: ``diameter``, ``slot`` (slot width, m), ``offset`` (lateral start offset of
    the hand, m), ``period``.
    """
    d = pick(params, "diameter", gen, 0.006, 0.014)
    sec = bundle(d, effective_modulus=pick(params, "modulus", gen, 1e6, 5e6, log=True))
    spacing = pick(params, "spacing", gen, 0.012, 0.018)
    slot = pick(params, "slot", gen, 2.5 * d, 4.0 * d)
    offset = pick(params, "offset", gen, 0.1, 0.25)
    period = pick(params, "period", gen, 1.5, 2.5)
    dt = float(params.get("dt", 1 / 120))
    z = 0.3
    waypoints = [(0.25, offset, z + 0.05), (0.33, 0.0, z), (0.6, 0.0, z)]
    start = vec(waypoints[0])

    def carried(t: float) -> tuple[torch.Tensor, torch.Tensor]:
        u = 2.0 * cycle(2.0 * period)(t)  # 0 -> 2 over one period, eased at both ends
        p0, p1, p2 = (vec(w) for w in waypoints)
        pos = p0 + (p1 - p0) * min(u, 1.0) + (p2 - p1) * max(u - 1.0, 0.0)
        return torch.eye(3, dtype=torch.float64), pos - start

    hand = RigidMotion(carried)
    b = HarnessBuilder(spacing)
    c = b.chain(
        arc_path(vec((-0.1, 0.0, z)), start, 1.15, vec((0.0, 0.0, -1.0)), spacing), sec, name="lead"
    )
    b.connector(c, 0)
    b.connector(c, -1, hand)
    b.clip("body_clip", b.nearest(c, vec((0.0, 0.0, z))))
    dev = device_of(params)
    gap = 0.5 * slot
    obstacles = [
        box("plate_left", (0.45, -gap - 0.1, z), (0.004, 0.1, 0.1), dev),
        box("plate_right", (0.45, gap + 0.1, z), (0.004, 0.1, 0.1), dev),
        box("plate_lower", (0.45, 0.0, z - gap - 0.1), (0.004, gap, 0.1), dev),
        plane("floor", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), dev),
    ]
    return assemble(
        "harness_insertion",
        b,
        obstacles,
        dev=dev,
        dt=dt,
        steps=_steps(params, period, dt),
        meta={"description": "connector insertion", "period": period, "slot": slot},
        **_common(params, gen),
    )


@register("route", "A harness read from a routing file (centre lines, clips, obstacles)")
def route(params: dict[str, Any], gen: torch.Generator) -> HarnessProblem:
    """Cables, clips and obstacles from a routing JSON or centre-line CSV file.

    ``path``: a routing JSON or centre-line CSV (:mod:`frontier_nedo_harness.routing`), or
    ``routing``: the same content as a mapping. Other parameters override the file's
    ``simulation`` block (``dt``, ``steps``, ``quasi_static``) and its contact model
    (``contact``: penalty or cubic, ``gap_ratio``, ``contact_stiffness_scale``)."""
    from .routing import load_routing, problem_from_routing

    spec = dict(params["routing"]) if "routing" in params else load_routing(params["path"])
    sim = dict(spec.get("simulation", {}))
    for key in ("dt", "steps", "quasi_static", "spacing"):
        if key in params:
            sim[key] = params[key]
    spec["simulation"] = sim
    contact = dict(spec.get("contact", {}))
    for key, name in (
        ("contact", "kind"),
        ("gap_ratio", "gap_ratio"),
        ("contact_stiffness_scale", "stiffness_scale"),
    ):
        if key in params:
            contact[name] = params[key]
    spec["contact"] = contact
    return problem_from_routing(spec, device_of(params))
