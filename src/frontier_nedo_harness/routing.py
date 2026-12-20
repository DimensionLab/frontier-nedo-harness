# SPDX-License-Identifier: Apache-2.0
"""Routing input: cable centre lines, connectors, clips, ties, obstacles and motions.

Two open formats are read.

**Routing JSON** (``*.json``)::

    {
      "units": "mm",                         # "m" (default) or "mm"
      "sections": {
        "trunk": {"type": "bundle", "diameter": 12, "modulus": 2.0e6, "min_bend_ratio": 6},
        "hose":  {"type": "hose", "outer_diameter": 32, "wall": 4, "modulus": 8.0e6},
        "probe": {"type": "custom", "diameter": 5, "ei": 1e-4, "ea": 1e5,
                  "linear_density": 0.05, "min_bend_radius": 30}
      },
      "cables": [
        {"name": "trunk", "section": "trunk", "points": [[0, 0, 300], [330, 0, 300], ...],
         "start": {"connector": true}, "end": {"connector": true, "motion": "door"},
         "slack": 1.04, "sag": [0, 0, -1], "moulded": false},
        {"name": "branch", "section": "trunk", "points": [[820, 0, 300], [870, 220, 120]],
         "branch_of": "trunk", "end": {"connector": true}}
      ],
      "clips": [{"cable": "trunk", "at": [330, 0, 300], "axis": [1, 0, 0], "name": "rail"}],
      "ties": [{"a": {"cable": "thin", "at": [100, 25, 300]},
                "b": {"cable": "trunk", "at": [100, 0, 300]}}],
      "obstacles": [
        {"name": "floor", "kind": "plane", "point": [0, 0, 0], "normal": [0, 0, 1]},
        {"name": "door", "kind": "box", "center": [320, 55, 600], "half": [300, 12, 300],
         "motion": "door"}
      ],
      "motions": {
        "door": {"type": "hinge", "pivot": [0, 0, 0], "axis": [0, 0, 1], "angle_deg": 70,
                 "period": 2.0, "profile": "cycle"},
        "seat": {"type": "slide", "direction": [1, 0, 0], "distance": 120, "period": 2.0,
                 "profile": "sine"}
      },
      "contact": {"stiffness": 1.0e7, "friction": 0.4, "self_contact": true,
                  "kind": "penalty", "gap_ratio": 1.0},
      "clip_stiffness": 2.0e4,
      "simulation": {"dt": 0.008333, "steps": 240, "quasi_static": false, "spacing": 15}
    }

Lengths follow ``units``; stiffness and density values are always SI. ``contact.kind``
``cubic`` uses Ando's cubic barrier of width ``gap_ratio`` cable radii instead of the penalty
(:func:`.builder.contact_terms`). A cable with two
points and ``slack`` starts as a parabola of that length ratio bulging along ``sag``;
otherwise the polyline is the cable as routed (its length is the cable length). A branch
starts at the vertex of ``branch_of`` nearest to its first point (``"*"``: of the
nearest cable defined before it). ``motion`` profiles:
``cycle`` (0 -> 1 -> 0, eased), ``sine`` (0 -> +1 -> -1 -> 0), ``ramp`` (0 -> 1, eased).

**Centre-line CSV** (``*.csv``, as exported from a STEP harness model): one row per point,
header ``kind,name,x,y,z`` with optional ``ax,ay,az`` (clip axis) and ``section``.
``kind`` is ``point`` (centre-line point of cable ``name``, in order), ``breakout`` (cable
``name`` starts here, on the cable that passes nearest), ``clip`` (a clip on cable ``name``)
or ``connector`` (a connector at the cable end nearest to the point). A
JSON file can name a CSV as ``"centerlines_csv"`` to take its cables and clips from there
and keep sections, obstacles and motions in the JSON.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from frontier_nedo.contact import Obstacle
from frontier_nedo.motion import MovingObstacle, RigidMotion, cycle, hinge, slide

from .builder import HarnessBuilder, HarnessProblem, arc_path, assemble, resample, vec
from .sections import Section, bundle, custom, hose

LENGTH_KEYS = {
    "diameter",
    "outer_diameter",
    "wall",
    "min_bend_radius",
    "distance",
    "radius",
    "spacing",
}


def load_routing(path: str | Path) -> dict[str, Any]:
    """A routing JSON or centre-line CSV as a routing mapping."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        spec = read_centerlines_csv(p)
    else:
        spec = json.loads(p.read_text(encoding="utf-8"))
        csv_name = spec.pop("centerlines_csv", None)
        if csv_name:
            from_csv = read_centerlines_csv(p.parent / csv_name)
            spec.setdefault("cables", []).extend(from_csv["cables"])
            spec.setdefault("clips", []).extend(from_csv["clips"])
    spec.setdefault("name", p.stem)
    return spec


def read_centerlines_csv(path: str | Path) -> dict[str, Any]:
    """Cables, connectors and clips from a centre-line CSV (see the module docstring)."""
    cables: dict[str, dict[str, Any]] = {}
    clips: list[dict[str, Any]] = []
    connectors: list[tuple[str, list[float]]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            kind = row["kind"].strip().lower()
            name = row["name"].strip()
            p = [float(row["x"]), float(row["y"]), float(row["z"])]
            if kind == "point":
                cable = cables.setdefault(name, {"name": name, "points": []})
                cable["points"].append(p)
                if row.get("section"):
                    cable["section"] = row["section"].strip()
            elif kind == "breakout":
                cable = cables.setdefault(name, {"name": name, "points": []})
                cable["points"].insert(0, p)
                cable["branch_of"] = "*"
            elif kind == "clip":
                clip: dict[str, Any] = {"cable": name, "at": p}
                if row.get("ax"):
                    clip["axis"] = [float(row["ax"]), float(row["ay"]), float(row["az"])]
                clips.append(clip)
            elif kind == "connector":
                connectors.append((name, p))
            else:
                raise ValueError(f"{path}: unknown row kind {kind!r}")
    for name, p in connectors:
        pts = torch.tensor(cables[name]["points"], dtype=torch.float64)
        q = torch.tensor(p, dtype=torch.float64)
        end = "start" if float((pts[0] - q).norm()) <= float((pts[-1] - q).norm()) else "end"
        cables[name][end] = {"connector": True}
    return {"cables": list(cables.values()), "clips": clips}


def _profile(kind: str, period: float) -> Callable[[float], float]:
    def clamp(t: float) -> float:
        return min(max(t / period, 0.0), 1.0)

    if kind == "cycle":
        return cycle(period)
    if kind == "sine":
        return lambda t: math.sin(2.0 * math.pi * clamp(t))
    if kind == "ramp":
        return lambda t: 0.5 * (1.0 - math.cos(math.pi * clamp(t)))
    raise ValueError(f"unknown motion profile {kind!r}")


def _motion(spec: dict[str, Any], scale: float) -> RigidMotion:
    profile = _profile(str(spec.get("profile", "cycle")), float(spec.get("period", 1.0)))
    kind = spec["type"]
    if kind == "hinge":
        amplitude = (
            math.radians(float(spec["angle_deg"])) if "angle_deg" in spec else float(spec["angle"])
        )
        pivot = tuple(scale * float(v) for v in spec["pivot"])
        axis = tuple(float(v) for v in spec["axis"])
        return hinge(pivot, axis, lambda t: amplitude * profile(t))  # type: ignore[arg-type]
    if kind == "slide":
        distance = scale * float(spec["distance"])
        direction = tuple(float(v) for v in spec["direction"])
        return slide(direction, lambda t: distance * profile(t))  # type: ignore[arg-type]
    raise ValueError(f"unknown motion type {kind!r}")


def _section(spec: dict[str, Any], scale: float) -> Section:
    s = {k: (scale * float(v) if k in LENGTH_KEYS else v) for k, v in spec.items()}
    kind = s.pop("type", "bundle")
    if kind == "bundle":
        return bundle(
            float(s["diameter"]),
            effective_modulus=float(s.get("modulus", 2.0e6)),
            min_bend_ratio=float(s.get("min_bend_ratio", 6.0)),
        )
    if kind == "hose":
        return hose(
            float(s["outer_diameter"]),
            float(s["wall"]),
            modulus=float(s.get("modulus", 8.0e6)),
            filled=bool(s.get("filled", True)),
            min_bend_ratio=float(s.get("min_bend_ratio", 5.0)),
        )
    if kind == "custom":
        return custom(
            float(s["diameter"]),
            float(s["ei"]),
            float(s["ea"]),
            float(s["linear_density"]),
            min_bend_radius=float(s["min_bend_radius"]) if "min_bend_radius" in s else None,
            min_bend_ratio=float(s.get("min_bend_ratio", 6.0)),
        )
    raise ValueError(f"unknown section type {kind!r}")


def _obstacle(
    spec: dict[str, Any], scale: float, motions: dict[str, RigidMotion], dev: torch.device
) -> Obstacle:
    kind = spec["kind"]
    lengths = {"point", "center", "half", "a", "b", "radius"}
    params: dict[str, torch.Tensor | float] = {}
    for k, v in spec.items():
        if k in ("name", "kind", "motion"):
            continue
        if k == "radius":
            params[k] = scale * float(v)
        elif k == "rotation":
            params[k] = torch.tensor(v, dtype=torch.float32, device=dev)
        else:
            f = scale if k in lengths else 1.0
            params[k] = torch.tensor([f * float(c) for c in v], dtype=torch.float32, device=dev)
    motion = spec.get("motion")
    if motion:
        return MovingObstacle(spec["name"], kind, params, motions[motion])
    return Obstacle(spec["name"], kind, params)


def problem_from_routing(spec: dict[str, Any], dev: torch.device | str = "cpu") -> HarnessProblem:
    """Build a harness problem from a routing mapping (see the module docstring)."""
    dev = torch.device(dev)
    units = spec.get("units", "m")
    if units not in ("m", "mm"):
        raise ValueError(f"units must be 'm' or 'mm', got {units!r}")
    scale = 1e-3 if units == "mm" else 1.0
    sim = dict(spec.get("simulation", {}))
    sections = {k: _section(v, scale) for k, v in spec.get("sections", {}).items()}
    default = sections.get("default") or bundle(0.01)
    motions = {k: _motion(v, scale) for k, v in spec.get("motions", {}).items()}
    smallest = min((s.diameter for s in sections.values()), default=default.diameter)
    spacing = scale * float(sim["spacing"]) if "spacing" in sim else max(1.25 * smallest, 0.01)

    b = HarnessBuilder(spacing)
    chains: dict[str, list[int]] = {}

    def point(p: list[float]) -> torch.Tensor:
        return vec(tuple(scale * float(c) for c in p))  # type: ignore[arg-type]

    for cable in spec.get("cables", []):
        name = cable["name"]
        section = sections[cable["section"]] if "section" in cable else default
        pts = torch.stack([point(p) for p in cable["points"]])
        start = parent = None
        if "branch_of" in cable:
            if cable["branch_of"] == "*":
                allp, first = b.all_points(), pts[0]
                gaps = {k: float((allp[c] - first).norm(dim=-1).min()) for k, c in chains.items()}
                parent = chains[min(gaps, key=lambda k: gaps[k])]
            else:
                parent = chains[cable["branch_of"]]
            start = b.nearest(parent, pts[0])
            pts = torch.cat((b.all_points()[start : start + 1], pts[1:]))
        if len(pts) == 2 and float(cable.get("slack", 1.0)) > 1.0:
            sag = vec(tuple(cable.get("sag", (0.0, 0.0, -1.0))))  # type: ignore[arg-type]
            path = arc_path(pts[0], pts[1], float(cable["slack"]), sag, spacing)
        else:
            path = resample(pts, spacing)
        chain = b.chain(
            path,
            section,
            start=start,
            parent=parent,
            moulded=bool(cable.get("moulded", False)),
            name=name,
        )
        chains[name] = chain
        for key, end in (("start", 0), ("end", -1)):
            info = cable.get(key) or {}
            if info.get("connector"):
                if end == 0 and start is not None:
                    raise ValueError(f"cable {name!r}: a branch starts on its parent")
                b.connector(chain, end, motions[info["motion"]] if info.get("motion") else None)
    for k, clip in enumerate(spec.get("clips", [])):
        chain = chains[clip["cable"]]
        axis = tuple(float(c) for c in clip["axis"]) if clip.get("axis") else None
        b.clip(
            str(clip.get("name", f"clip{k}")),
            b.nearest(chain, point(clip["at"])),
            axis,  # type: ignore[arg-type]
            motions[clip["motion"]] if clip.get("motion") else None,
        )
    for tie in spec.get("ties", []):
        a, c = tie["a"], tie["b"]
        b.tie(
            b.nearest(chains[a["cable"]], point(a["at"])),
            b.nearest(chains[c["cable"]], point(c["at"])),
        )
    if not b.pins:
        raise ValueError("a routing needs at least one connector")
    obstacles = [_obstacle(o, scale, motions, dev) for o in spec.get("obstacles", [])]
    contact = spec.get("contact", {})
    dt = float(sim.get("dt", 1 / 120))
    return assemble(
        str(spec.get("name", "route")),
        b,
        obstacles,
        dev=dev,
        dt=dt,
        steps=int(sim.get("steps", 120)),
        quasi_static=bool(sim.get("quasi_static", False)),
        self_contact=bool(contact.get("self_contact", len(chains) > 1)),
        gravity=tuple(spec.get("gravity", (0.0, 0.0, -9.81))),  # type: ignore[arg-type]
        k_clip=float(spec.get("clip_stiffness", 2.0e4)),
        contact_stiffness=float(contact.get("stiffness", 1.0e7)),
        friction=float(contact.get("friction", 0.4)),
        meta={"description": spec.get("description", "routing file"), "units_in": units},
        contact=str(contact.get("kind", "penalty")),
        gap_ratio=float(contact.get("gap_ratio", 1.0)),
        contact_stiffness_scale=float(contact.get("stiffness_scale", 1.0)),
    )
