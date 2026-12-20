# SPDX-License-Identifier: Apache-2.0
"""Build a harness problem from rod centre lines, connectors, clips, ties and obstacles.

A harness is one body of rod polylines that share vertices at breakout points. Each
segment and bend carries the stiffness of its own section, so a trunk and thinner branches
live in one body. Connectors pin the last two vertices of a cable end (position and
direction); clips hold one vertex and its tangent; ties join two cables. Obstacles are
signed-distance shapes; connectors, clips and obstacles can follow rigid motions.

Outputs (``harness/...`` signals, units in the key) are what a packaging check needs:
clearance to fixed and moving parts, penetrations, contact force, the smallest bend radius
against the allowed one, axial force and strain, clip and tie reactions, cable length and
the slack of the tightest span.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from frontier_nedo import Problem
from frontier_nedo.contact import Obstacle, ObstacleContact, PairContact
from frontier_nedo.energy import StepContext
from frontier_nedo.mesh import Body, Scene
from frontier_nedo.motion import MovingObstacle, RigidMotion
from frontier_nedo.rods import Clips, ClipSet, RodNetwork, Ties, binormal, chain_bends

from .sections import Section, model_axial_stiffness

Vec = tuple[float, float, float]
# a signal returns a float or a 0-d tensor; tensors keep the step exportable
Signal = Callable[[torch.Tensor, StepContext], float | torch.Tensor]


# --------------------------------------------------------------------------------------
# centre lines


def vec(v: Vec | list[float], dev: torch.device | str | None = None) -> torch.Tensor:
    """Geometry is built in float64 on the CPU; obstacle data goes to ``dev`` in float32."""
    if dev is None:
        return torch.tensor(v, dtype=torch.float64)
    return torch.tensor(v, dtype=torch.float32, device=dev)


def resample(points: torch.Tensor, spacing: float) -> torch.Tensor:
    """Points every ~``spacing`` along a polyline; both ends are kept exactly."""
    points = points.double()
    seg = torch.diff(points, dim=0).norm(dim=-1)
    cum = torch.cat((seg.new_zeros(1), seg.cumsum(0)))
    total = float(cum[-1])
    n = max(2, int(math.ceil(total / spacing)) + 1)
    q = torch.linspace(0, total, n, dtype=torch.float64)
    k = torch.searchsorted(cum, q, right=True).clamp(1, len(cum) - 1) - 1
    frac = ((q - cum[k]) / seg[k].clamp_min(1e-12))[:, None]
    return points[k] + frac * (points[k + 1] - points[k])


def arc_path(
    a: torch.Tensor, b: torch.Tensor, slack: float, bulge: torch.Tensor, spacing: float
) -> torch.Tensor:
    """Points every ~``spacing`` from ``a`` to ``b`` on a parabola of length ``slack |b-a|``,
    bulging along ``bulge`` (made perpendicular to ``b - a``)."""
    a, b = a.double(), b.double()
    chord = b - a
    span = float(chord.norm())
    u = chord / span
    w = bulge.double() - (bulge.double() @ u) * u
    w = w / w.norm().clamp_min(1e-12)
    s = torch.linspace(0, 1, 401, dtype=torch.float64)

    def curve(amp: float) -> torch.Tensor:
        return a + s[:, None] * chord + (4 * amp * s * (1 - s))[:, None] * w

    def length(amp: float) -> float:
        return float(torch.diff(curve(amp), dim=0).norm(dim=-1).sum())

    target = max(slack, 1.0) * span
    lo, hi = 0.0, span
    while length(hi) < target:
        hi *= 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if length(mid) < target else (lo, mid)
    return resample(curve(0.5 * (lo + hi)), spacing)


# --------------------------------------------------------------------------------------
# what a harness problem keeps for outputs and files


@dataclass
class HarnessInfo:
    """Data the outputs and the VTK writer need besides the energy terms."""

    radius: torch.Tensor  # (N,) m, per vertex
    chains: list[list[int]]
    cable_names: list[str]
    clip_vertices: dict[str, int]  # clip label -> vertex
    pins: dict[int, RigidMotion | None]
    spans: torch.Tensor  # (S, 2) held vertex pairs along a chain
    span_of_segment: torch.Tensor  # (E,) span index per segment, -1 outside spans
    rod: RodNetwork | None = None


@dataclass(eq=False)
class HarnessProblem(Problem):
    """A :class:`frontier_nedo.Problem` with the harness data for outputs and files."""

    harness: HarnessInfo | None = None


@dataclass
class HarnessBuilder:
    """Collects rod chains, clips, ties and connector pins into one body."""

    spacing: float
    axial_ratio: float = 100.0
    points: list[torch.Tensor] = field(default_factory=list)
    count: int = 0
    segments: list[tuple[int, int]] = field(default_factory=list)
    seg_section: list[Section] = field(default_factory=list)
    bends: list[tuple[int, int, int]] = field(default_factory=list)
    bend_section: list[Section] = field(default_factory=list)
    bend_rest: list[bool] = field(default_factory=list)  # keep the initial curvature as rest
    bend_checked: list[bool] = field(default_factory=list)  # False: breakout junction
    vertex_section: dict[int, Section] = field(default_factory=dict)
    pins: dict[int, RigidMotion | None] = field(default_factory=dict)
    clips: list[tuple[str, int, Vec | None, RigidMotion | None]] = field(default_factory=list)
    ties: list[tuple[int, int]] = field(default_factory=list)
    chains: list[list[int]] = field(default_factory=list)
    names: list[str] = field(default_factory=list)

    def vertex_ei(self, n: int, dev: torch.device | str) -> torch.Tensor:
        """Bending stiffness (N m^2) of the section at each of ``n`` vertices."""
        return torch.tensor([self.vertex_section[v].ei for v in range(n)], device=dev)

    def chain(
        self,
        path: torch.Tensor,
        section: Section,
        *,
        start: int | None = None,
        parent: list[int] | None = None,
        moulded: bool = False,
        name: str = "",
    ) -> list[int]:
        """Add a rod along ``path``. With ``start`` its first point is that existing vertex
        (a breakout on ``parent``), and the junction bend keeps its initial angle."""
        pts = path[1:] if start is not None else path
        ids = list(range(self.count, self.count + pts.shape[0]))
        self.points.append(pts.double())
        self.count += pts.shape[0]
        chain = ([start] if start is not None else []) + ids
        for v in ids:
            self.vertex_section[v] = section
        for i, j in zip(chain[:-1], chain[1:], strict=True):
            self.segments.append((i, j))
            self.seg_section.append(section)
        for b in chain_bends(chain):
            self.bends.append(b)
            self.bend_section.append(section)
            self.bend_rest.append(moulded)
            self.bend_checked.append(True)
        if start is not None and parent is not None:
            k = parent.index(start)
            for nb in sorted(
                {parent[max(k - 1, 0)], parent[min(k + 1, len(parent) - 1)]} - {start}
            ):
                self.bends.append((nb, start, chain[1]))
                self.bend_section.append(section)
                self.bend_rest.append(True)
                self.bend_checked.append(False)
        self.chains.append(chain)
        self.names.append(name or f"cable{len(self.chains) - 1}")
        return chain

    def connector(self, chain: list[int], end: int, motion: RigidMotion | None = None) -> None:
        """Pin the last two vertices at one end of a chain (``end`` 0 or -1)."""
        for v in chain[:2] if end == 0 else chain[-2:]:
            self.pins[v] = motion

    def clip(
        self, name: str, vertex: int, axis: Vec | None = None, motion: RigidMotion | None = None
    ) -> None:
        self.clips.append((name, vertex, axis, motion))

    def tie(self, a: int, b: int) -> None:
        self.ties.append((a, b))

    def all_points(self) -> torch.Tensor:
        return torch.cat(self.points)

    def nearest(self, chain: list[int], point: torch.Tensor) -> int:
        x = self.all_points()
        return chain[int((x[chain] - point.to(x)).norm(dim=-1).argmin())]

    def _spans(self) -> tuple[list[tuple[int, int]], list[int]]:
        held = set(self.pins) | {v for _, v, _, _ in self.clips}
        seg_index = {s: k for k, s in enumerate(self.segments)}
        spans: list[tuple[int, int]] = []
        span_of = [-1] * len(self.segments)
        for chain in self.chains:
            marks = [i for i, v in enumerate(chain) if v in held]
            for i, j in zip(marks[:-1], marks[1:], strict=True):
                if j - i < 2:  # the two pinned vertices of one connector
                    continue
                for k in range(i, j):
                    span_of[seg_index[(chain[k], chain[k + 1])]] = len(spans)
                spans.append((chain[i], chain[j]))
        return spans, span_of

    def build(
        self,
        dev: torch.device | str,
        name: str = "harness",
        k_clip: float = 2.0e4,
        k_tie: float = 5.0e3,
    ) -> tuple[Scene, list[Any], HarnessInfo]:
        rest = self.all_points().float().to(dev)
        n = rest.shape[0]
        seg = torch.tensor(self.segments, dtype=torch.long, device=dev)
        bends = torch.tensor(self.bends, dtype=torch.long, device=dev)
        pinned = torch.zeros(n, dtype=torch.bool, device=dev)
        pinned[list(self.pins)] = True
        # lumped mass from each segment's linear density
        length = (rest[seg[:, 1]] - rest[seg[:, 0]]).norm(dim=-1)
        rho = torch.tensor([s.linear_density for s in self.seg_section], device=dev)
        mass = torch.zeros(n, device=dev)
        for k in range(2):
            mass.index_add_(0, seg[:, k], 0.5 * length * rho)
        scene = Scene([Body(name, rest, segments=seg, pinned=pinned, density=1.0)])
        scene.mass = mass.clamp_min(1e-9)
        f32 = {"dtype": torch.float32, "device": dev}
        ea = torch.tensor(
            [model_axial_stiffness(s, self.spacing, self.axial_ratio) for s in self.seg_section],
            **f32,
        )
        keep = torch.tensor(self.bend_rest, device=dev)
        kappa0 = torch.where(keep, binormal(rest, bends).norm(dim=-1), 0.0)
        rod = RodNetwork(
            scene,
            seg,
            bends,
            ea,
            torch.tensor([s.ei for s in self.bend_section], **f32),
            kappa0,
            ea_physical=torch.tensor([s.ea for s in self.seg_section], **f32),
            # a breakout is a split of the bundle, not a bend: its angle is not checked
            min_bend_radius=torch.tensor(
                [
                    s.min_bend_radius if checked else 0.0
                    for s, checked in zip(self.bend_section, self.bend_checked, strict=True)
                ],
                **f32,
            ),
        )
        terms: list[Any] = [rod]
        # clips: neighbours along the chain, axis from the initial tangent unless given
        groups: dict[str, list[tuple[int, Vec | None, RigidMotion | None]]] = {}
        for cname, v, axis, motion in self.clips:
            groups.setdefault(cname, []).append((v, axis, motion))
        nbrs: dict[int, list[int]] = {}
        for i, j in self.segments:
            nbrs.setdefault(i, []).append(j)
            nbrs.setdefault(j, []).append(i)
        sets, clip_vertices = [], {}
        for cname, items in groups.items():
            verts = [v for v, _, _ in items]
            nb = torch.tensor(
                [(nbrs[v] + nbrs[v])[:2] for v in verts], dtype=torch.long, device=dev
            )
            tangents = torch.nn.functional.normalize(rest[nb[:, 1]] - rest[nb[:, 0]], dim=-1)
            axes = torch.stack(
                [
                    torch.nn.functional.normalize(torch.tensor(ax, **f32), dim=0)
                    if ax is not None
                    else tangents[i]
                    for i, (_, ax, _) in enumerate(items)
                ]
            )
            labels = [f"{cname}/{i}" for i in range(len(verts))]
            clip_vertices.update(dict(zip(labels, verts, strict=True)))
            sets.append(
                ClipSet(
                    cname,
                    torch.tensor(verts, dtype=torch.long, device=dev),
                    nb,
                    rest[verts],
                    axes,
                    k_hold=k_clip,
                    k_align=0.1 * k_clip,
                    motion=items[0][2],
                    labels=labels,
                )
            )
        if sets:
            terms.append(Clips(sets))
        if self.ties:
            pairs = torch.tensor(self.ties, dtype=torch.long, device=dev)
            l0 = (rest[pairs[:, 0]] - rest[pairs[:, 1]]).norm(dim=-1)
            terms.append(Ties(pairs, l0, k_tie))
        spans, span_of = self._spans()
        info = HarnessInfo(
            radius=torch.tensor([self.vertex_section[v].radius for v in range(n)], **f32),
            chains=self.chains,
            cable_names=self.names,
            clip_vertices=clip_vertices,
            pins=self.pins,
            spans=torch.tensor(spans, dtype=torch.long, device=dev).reshape(-1, 2),
            span_of_segment=torch.tensor(span_of, dtype=torch.long, device=dev),
            rod=rod,
        )
        return scene, terms, info


def pinned_targets(
    scene: Scene, pins: dict[int, RigidMotion | None]
) -> Callable[[float], torch.Tensor]:
    idx = torch.nonzero(scene.pinned).flatten().tolist()
    rest = scene.rest.detach().cpu().double()

    def targets(t: float) -> torch.Tensor:
        out = rest[idx].clone()
        for k, v in enumerate(idx):
            m = pins.get(v)
            if m is not None:
                out[k] = m.apply(rest[v : v + 1], t)[0]
        return out.to(scene.rest.dtype).to(scene.rest.device)

    return targets


CONTACT_KINDS = ("penalty", "cubic")


def cubic_contact(r: float, mass: float, ei: float, *, spacing: float, dt: float | None,
                  gap_ratio: float = 1.0, scale: float = 1.0) -> tuple[float, float]:  # fmt: skip
    """Radius and stiffness of :class:`ObstacleContact` for Ando's cubic barrier.

    The barrier ``kappa (dhat - g)^3 / (3 dhat)`` on the surface gap ``g = d - r`` is the
    cubic penalty ``k (r' - d)^3`` with ``r' = r + dhat`` and ``k = kappa / (3 dhat)``. Its
    curvature ``2 kappa (dhat - g) / dhat`` stays within a few ``kappa`` while the update
    limit keeps centres outside the obstacle (``g > -r``). ``kappa`` is as stiff as what the
    barrier pushes against (Ando 2024): the vertex's inertia ``m / dt^2`` (none in load
    steps) plus the cable's own bending stiffness across it, ``19 EI / l^3`` (as for the
    guidewire in ``frontier_nedo_surgical``). ``dhat = gap_ratio * r``.
    """
    dhat = gap_ratio * r
    kappa = scale * ((mass / dt**2 if dt else 0.0) + 19.0 * ei / spacing**3)
    return r + dhat, kappa / (3.0 * dhat)


def contact_terms(
    scene: Scene,
    radius: torch.Tensor,
    obstacles: list[Obstacle],
    *,
    stiffness: float,
    friction: float,
    spacing: float,
    self_contact: bool = True,
    kind: str = "penalty",
    ei: torch.Tensor | None = None,
    dt: float | None = None,
    gap_ratio: float = 1.0,
    stiffness_scale: float = 1.0,
) -> list[Any]:
    """Obstacle contact per cable radius, and cable-cable contact.

    ``kind`` ``penalty`` (default): a cubic penalty of stiffness ``stiffness`` on vertices
    closer than their radius. ``cubic``: Ando's cubic barrier from :func:`cubic_contact`,
    with ``ei`` the bending stiffness per vertex and ``dt`` the step (``None`` for load
    steps); cable-cable contact keeps the penalty.
    """
    if kind not in CONTACT_KINDS:
        raise ValueError(f"contact must be one of {CONTACT_KINDS}, not {kind!r}")
    terms: list[Any] = []
    for i, r in enumerate(sorted(set(radius.tolist()))):
        verts = torch.nonzero((radius - r).abs() < 1e-9).flatten()
        r_term, k_term = float(r), stiffness
        if kind == "cubic":
            if ei is None:
                raise ValueError("contact: cubic needs the bending stiffness per vertex")
            r_term, k_term = cubic_contact(
                float(r),
                float(scene.mass[verts].median()),
                float(ei[verts].median()),
                spacing=spacing,
                dt=dt,
                gap_ratio=gap_ratio,
                scale=stiffness_scale,
            )
        term = ObstacleContact(
            obstacles,
            verts,
            radius=r_term,
            stiffness=k_term,
            friction=friction,
            label=f"group{i}",
        )
        # the cable's own radius: clearance is measured from the cable surface, so with the
        # barrier a cable held off an obstacle reads its real gap (up to the barrier width)
        term.cable_radius = float(r)  # type: ignore[attr-defined]
        terms.append(term)
    if self_contact:
        r_max = float(radius.max())
        terms.append(
            PairContact(
                scene,
                radius=2 * r_max,
                query_radius=4 * r_max + spacing,
                stiffness=stiffness,
                rest_exclusion=6 * r_max + 2 * spacing,
            )
        )
    return terms


# --------------------------------------------------------------------------------------
# outputs


def clearance(
    contact: ObstacleContact, x: torch.Tensor, ctx: StepContext
) -> dict[str, torch.Tensor]:
    """Surface clearance (m) of the contact's vertices to fixed and to moving obstacles: the
    distance from the cable surface (the cable's radius, not the contact radius, which the
    cubic barrier widens), so it is the geometric gap in either contact model."""
    p = x[contact.vertices]
    radius = getattr(contact, "cable_radius", contact.r)
    out = {}
    for moving in (False, True):
        obs = [o for o in contact.obstacles if isinstance(o, MovingObstacle) == moving]
        if obs:
            d = torch.stack([o.sdf(p, ctx) for o in obs]).min(0).values
            out["moving" if moving else "static"] = d - radius
    return out


def span_slack(info: HarnessInfo, x: torch.Tensor) -> torch.Tensor:
    """Cable length over the straight distance, per span between held vertices."""
    if not info.spans.numel():
        return x.new_zeros(0)
    seg = info.rod.segments if info.rod is not None else None
    assert seg is not None
    length = (x[seg[:, 1]] - x[seg[:, 0]]).norm(dim=-1)
    inside = info.span_of_segment >= 0
    arc = x.new_zeros(info.spans.shape[0]).index_add_(
        0, info.span_of_segment[inside], length[inside]
    )
    chord = (x[info.spans[:, 1]] - x[info.spans[:, 0]]).norm(dim=-1)
    return arc / chord.clamp_min(1e-12)


def harness_signals(terms: list[Any], info: HarnessInfo) -> dict[str, Signal]:
    """The packaging outputs of a harness problem, evaluated on a state.

    Every signal is a tensor expression, so an exported step computes them in its graph.
    """
    rod = next(t for t in terms if isinstance(t, RodNetwork))
    contacts = [t for t in terms if isinstance(t, ObstacleContact)]
    clips = next((t for t in terms if isinstance(t, Clips)), None)
    ties = next((t for t in terms if isinstance(t, Ties)), None)
    checked = rod.min_bend_radius > 0
    allowed = float(rod.min_bend_radius[checked].min()) if bool(checked.any()) else math.inf
    barrier = max((c.r - getattr(c, "cable_radius", c.r) for c in contacts), default=0.0)

    def min_clearance(kind: str) -> Signal:
        def fn(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
            values = [clearance(c, x, ctx).get(kind) for c in contacts]
            found = [v.min() for v in values if v is not None and v.numel()]
            return 1000.0 * torch.stack(found).min() if found else x.new_tensor(1000.0)

        return fn

    def contact_force(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        total = x.new_zeros(())
        for c in contacts:
            total = total + (3 * c.k * (c.r - c.distances(x, ctx)).clamp_min(0).square()).sum()
        return total

    def penetrations(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        # rod centre line inside an obstacle: a pass-through, not penalty compliance
        total = x.new_zeros(())
        for c in contacts:
            total = total + (c.distances(x, ctx) < 0).sum().to(x.dtype)
        return total

    def bend_radius_mm(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        kappa = rod.curvature(x)[checked]
        if not kappa.numel():
            return x.new_tensor(math.inf)
        return 1000.0 / kappa.max().clamp_min(1e-9)

    def bend_radius_ratio(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        ratio = rod.bend_radius_ratio(x)
        return ratio.min() if ratio.numel() else x.new_tensor(math.inf)

    def max_strain(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        return (rod.axial_force(x) / rod.ea_physical.to(x.dtype)).abs().max()

    def length(x: torch.Tensor, ctx: StepContext) -> torch.Tensor:
        seg = rod.segments
        return (x[seg[:, 1]] - x[seg[:, 0]]).norm(dim=-1).sum()

    out: dict[str, Signal] = {
        "harness/min_clearance_mm": min_clearance("static"),
        "harness/penetrations": penetrations,
        "harness/contact_force_n": contact_force,
        # the cubic barrier holds contacting cable off obstacles by up to this width, so
        # min_clearance reads up to this much higher than with the penalty (0 for the penalty)
        "harness/contact_barrier_mm": lambda x, ctx: x.new_tensor(1000.0 * barrier),
        "harness/min_bend_radius_mm": bend_radius_mm,
        "harness/allowed_bend_radius_mm": lambda x, ctx: 1000.0 * allowed,
        "harness/min_bend_radius_ratio": bend_radius_ratio,
        "harness/max_axial_force_n": lambda x, ctx: rod.axial_force(x).abs().max(),
        "harness/max_axial_strain": max_strain,
        "harness/length_m": length,
    }
    if info.spans.numel():
        out["harness/min_span_slack"] = lambda x, ctx: span_slack(info, x).min()
    if any(isinstance(o, MovingObstacle) for c in contacts for o in c.obstacles):
        out["harness/min_clearance_moving_mm"] = min_clearance("moving")
    if clips is not None:
        out["harness/max_clip_load_n"] = lambda x, ctx: clips.loads(x, ctx.t).max()
        for k, label in enumerate(clips.labels()):
            out[f"harness/clip_load_n/{label}"] = lambda x, ctx, k=k: clips.loads(x, ctx.t)[k]
    if ties is not None:
        out["harness/max_tie_load_n"] = lambda x, ctx: ties.loads(x).max()
    return out


# --------------------------------------------------------------------------------------
# obstacles and problem assembly


def box(name: str, center: Vec, half: Vec, dev: Any, motion: RigidMotion | None = None) -> Obstacle:
    params: dict[str, torch.Tensor | float] = {"center": vec(center, dev), "half": vec(half, dev)}
    return MovingObstacle(name, "box", params, motion) if motion else Obstacle(name, "box", params)


def capsule(
    name: str, a: Vec, b: Vec, radius: float, dev: Any, motion: RigidMotion | None = None
) -> Obstacle:
    params: dict[str, torch.Tensor | float] = {"a": vec(a, dev), "b": vec(b, dev), "radius": radius}
    if motion:
        return MovingObstacle(name, "capsule", params, motion)
    return Obstacle(name, "capsule", params)


def plane(name: str, point: Vec, normal: Vec, dev: Any) -> Obstacle:
    return Obstacle(name, "plane", {"point": vec(point, dev), "normal": vec(normal, dev)})


def assemble(
    name: str,
    builder: HarnessBuilder,
    obstacles: list[Obstacle],
    *,
    dev: torch.device | str,
    dt: float,
    steps: int,
    k_clip: float,
    contact_stiffness: float,
    friction: float,
    quasi_static: bool = False,
    self_contact: bool = True,
    gravity: Vec = (0.0, 0.0, -9.81),
    meta: dict[str, Any] | None = None,
    contact: str = "penalty",
    gap_ratio: float = 1.0,
    contact_stiffness_scale: float = 1.0,
) -> HarnessProblem:
    scene, terms, info = builder.build(dev, k_clip=k_clip)
    terms += contact_terms(
        scene,
        info.radius,
        obstacles,
        stiffness=contact_stiffness,
        friction=friction,
        spacing=builder.spacing,
        self_contact=self_contact,
        kind=contact,
        ei=builder.vertex_ei(scene.mass.shape[0], dev) if contact == "cubic" else None,
        dt=None if quasi_static else dt,
        gap_ratio=gap_ratio,
        stiffness_scale=contact_stiffness_scale,
    )
    return HarnessProblem(
        name,
        scene,
        terms,
        dt=dt,
        steps=steps,
        gravity=gravity,
        pinned_targets=pinned_targets(scene, info.pins),
        obstacles=obstacles,
        quasi_static=quasi_static,
        meta={
            "domain": "harness",
            "units": "SI",
            "rod_radius": float(info.radius.max()),
            **(meta or {}),
        },
        signal_fns=harness_signals(terms, info),
        newton_reference=True,
        newton_tolerance=1e-6,
        harness=info,
    )
