# SPDX-License-Identifier: Apache-2.0
"""Write harness results as VTK XML files that ParaView opens.

One time step is one ``.vtp`` (PolyData) file per part: the cables (poly-lines with
per-point radius, clearance, bend-radius ratio, axial force and strain, clip load, contact
force) and every obstacle as a triangle surface in its position at that time (a door on
its hinge is drawn rotated). A ``.pvd`` collection lists all files with their times, so
ParaView plays the motion with one ``File > Open``. Apply the ``Tube`` filter with *Vary
Radius: By Absolute Scalar* on ``radius`` to see the cables at their diameter.

Files are ASCII and need no VTK installation.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from xml.sax.saxutils import quoteattr

import torch
from frontier_nedo.drawing import obstacle_surface
from frontier_nedo.motion import MovingObstacle

from .builder import HarnessProblem


def _numbers(values: torch.Tensor) -> str:
    flat = values.detach().cpu().double().reshape(-1).tolist()
    return " ".join(f"{v:.9g}" for v in flat)


def _ints(values: Sequence[int]) -> str:
    return " ".join(str(int(v)) for v in values)


def _arrays(tag: str, data: dict[str, torch.Tensor] | None) -> list[str]:
    if not data:
        return []
    lines = [f"<{tag}>"]
    for name, values in data.items():
        comps = 1 if values.ndim == 1 else int(values.shape[1])
        lines.append(
            f'<DataArray type="Float64" Name={quoteattr(name)} '
            f'NumberOfComponents="{comps}" format="ascii">{_numbers(values)}</DataArray>'
        )
    lines.append(f"</{tag}>")
    return lines


def write_vtp(
    path: Path,
    points: torch.Tensor,
    cells: list[list[int]],
    kind: str,
    point_data: dict[str, torch.Tensor] | None = None,
    field_data: dict[str, float] | None = None,
) -> Path:
    """One PolyData file: ``points`` (N, 3), ``cells`` as ``Lines`` (poly-lines) or
    ``Polys`` (polygons), scalar or vector point arrays (N,) / (N, 3), and scalar field data
    (time, case values)."""
    if kind not in ("Lines", "Polys"):
        raise ValueError(kind)
    offsets, connectivity = [], []
    for cell in cells:
        connectivity += cell
        offsets.append(len(connectivity))
    counts = {"Lines": 0, "Polys": 0}
    counts[kind] = len(cells)
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">',
        "<PolyData>",
    ]
    if field_data:
        lines.append("<FieldData>")
        for name, value in field_data.items():
            lines.append(
                f'<DataArray type="Float64" Name={quoteattr(name)} NumberOfTuples="1" '
                f'format="ascii">{float(value):.12g}</DataArray>'
            )
        lines.append("</FieldData>")
    lines.append(
        f'<Piece NumberOfPoints="{points.shape[0]}" NumberOfVerts="0" '
        f'NumberOfLines="{counts["Lines"]}" NumberOfStrips="0" '
        f'NumberOfPolys="{counts["Polys"]}">'
    )
    lines += _arrays("PointData", point_data)
    lines += [
        "<Points>",
        f'<DataArray type="Float64" NumberOfComponents="3" format="ascii">{_numbers(points)}'
        "</DataArray>",
        "</Points>",
        f"<{kind}>",
        f'<DataArray type="Int64" Name="connectivity" format="ascii">{_ints(connectivity)}'
        "</DataArray>",
        f'<DataArray type="Int64" Name="offsets" format="ascii">{_ints(offsets)}</DataArray>',
        f"</{kind}>",
        "</Piece>",
        "</PolyData>",
        "</VTKFile>",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_pvd(path: Path, entries: list[tuple[float, str, str]]) -> Path:
    """A ParaView collection: ``(time, part, file name relative to the .pvd)``."""
    parts = sorted({p for _, p, _ in entries})
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="1.0" byte_order="LittleEndian">',
        "<Collection>",
    ]
    for t, part, name in entries:
        lines.append(
            f'<DataSet timestep="{t:.9g}" group="" part="{parts.index(part)}" '
            f"name={quoteattr(part)} file={quoteattr(name)}/>"
        )
    lines += ["</Collection>", "</VTKFile>"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_rollout_vtk(
    problem: HarnessProblem,
    positions: Sequence[torch.Tensor],
    times: Sequence[float],
    out_dir: str | Path,
    name: str,
    *,
    fields: Sequence[dict[str, torch.Tensor]] | None = None,
    signals: Sequence[dict[str, float]] | None = None,
    every: int = 1,
) -> Path:
    """Write ``positions`` (one (N, 3) tensor per time) as ``<out_dir>/<name>.pvd`` with one
    cable file and one file per obstacle per written step (``.vtp``). Returns the ``.pvd``
    path."""
    out = Path(out_dir)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    info = problem.harness
    cells = [list(map(int, c)) for c in info.chains] if info is not None else []
    radius = info.radius.detach().cpu() if info is not None else None
    extent = float(torch.stack(list(positions)).abs().max()) * 1.5 + 0.1
    surfaces = {o.name: obstacle_surface(o, extent) for o in problem.obstacles}
    entries: list[tuple[float, str, str]] = []
    for k in range(0, len(positions), max(every, 1)):
        x, t = positions[k].detach().cpu().double(), float(times[k])
        data: dict[str, torch.Tensor] = {}
        if radius is not None:
            data["radius"] = radius
        if fields is not None and k < len(fields):
            data.update({key: v.detach().cpu() for key, v in fields[k].items()})
        data["displacement"] = x - positions[0].detach().cpu().double()
        field_data = {"TimeValue": t}
        if signals is not None and k < len(signals):
            field_data.update({key: v for key, v in signals[k].items()})
        file = f"{name}/cables_{k:05d}.vtp"
        write_vtp(out / file, x, cells, "Lines", data, field_data)
        entries.append((t, "cables", file))
        for o in problem.obstacles:
            p, f = surfaces[o.name]
            p = p.double()
            if isinstance(o, MovingObstacle):
                p = o.motion.apply(p, t)
            elif problem.controls is not None:
                shift = problem.controls(t).get(f"obstacle_offset/{o.name}")
                if shift is not None:
                    p = p + torch.as_tensor(shift, dtype=torch.float64)
            ofile = f"{name}/{o.name}_{k:05d}.vtp"
            write_vtp(out / ofile, p, f.tolist(), "Polys", None, {"TimeValue": t})
            entries.append((t, o.name, ofile))
    return write_pvd(out / f"{name}.pvd", entries)
