"""BIM workbench helpers that run *inside* FreeCAD.

This module is installed with the bridge and runs inside FreeCAD. The
versioned dispatcher at the end exposes only the operations registered below.

Design notes:

- The model is made of FreeCAD's own parametric BIM objects (``Arch``), so
  everything stays editable by hand. IFC is written from it on request.
- Lengths are millimetres. Every length argument also accepts a string with a
  unit, such as ``"3 m"``. Plan points are ``[x, y]`` or a grid reference.
- Every change is one FreeCAD transaction. If an operation raises, or if the
  recompute leaves a new invalid object, the transaction is aborted.
- Walls are one object per straight segment. The intended axis of a wall is
  kept in ``McpStart``/``McpEnd``; its base line is trimmed or extended so that
  walls that meet do not overlap. A base line edited by hand wins over the
  stored axis.
- Openings store nothing: their position is read back from the placement.

Targets FreeCAD 26.3.
"""

from __future__ import annotations

import ast
import base64
import difflib
import hashlib
import io
import itertools
import json
import math
import os
import re
import sys
import types
import uuid
from contextlib import contextmanager, nullcontext, suppress
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any

import FreeCAD

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

BIM_API_VERSION = 1
TOL = 0.5  # mm; points closer than this are the same corner
PROP_GROUP = "MCP"
MAX_LIST = 200
MAX_DETAILS = 40  # elements in a change report with old and new values

V = FreeCAD.Vector


class BimError(ValueError):
    """A request that cannot be carried out, with a message for the caller."""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_OPERATIONS: dict[str, tuple[Callable[..., Any], bool]] = {}


def _operation(name: str, *, changes: bool) -> Callable[[Any], Any]:
    """Register an operation. ``changes`` wraps it in a transaction."""

    def register(function: Any) -> Any:
        _OPERATIONS[name] = (function, changes)
        return function

    return register


# ---------------------------------------------------------------------------
# Values, points and object lookup
# ---------------------------------------------------------------------------


def _number(value: Any, what: str, unit: str) -> float:
    if isinstance(value, bool) or value is None:
        raise BimError(f"{what} must be a number or a string with a unit")
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        try:
            quantity = FreeCAD.Units.Quantity(str(value))
            plain = quantity.Unit == FreeCAD.Units.Unit()
            result = float(quantity.Value if plain else quantity.getValueAs(unit))
        except Exception as error:
            raise BimError(f"{what}: cannot read {value!r} as {unit}") from error
    if not math.isfinite(result):
        raise BimError(f"{what} must be finite")
    return result


def _length(value: Any, what: str, *, minimum: float | None = None) -> float:
    """Read a length in mm."""
    result = _number(value, what, "mm")
    if minimum is not None and result < minimum:
        raise BimError(f"{what} must be at least {minimum:g} mm, got {result:g} mm")
    return result


def _positive(value: Any, what: str) -> float:
    return _length(value, what, minimum=1.0)


def _angle(value: Any, what: str) -> float:
    return _number(value, what, "deg")


def _r(value: Any, digits: int = 1) -> float:
    number = round(float(value), digits)
    return 0.0 if number == 0 else number


def _xy(point: Any) -> list[float]:
    return [_r(point.x), _r(point.y)]


def _xyz(point: Any) -> list[float]:
    return [_r(point.x), _r(point.y), _r(point.z)]


def _find(doc: Any, ref: Any, *, imported: bool = False) -> Any:
    """Find an object by id (internal name) or by unique label.

    Objects of an imported IFC file are only found when asked for.
    """
    if not isinstance(ref, str) or not ref:
        raise BimError("An object id must be a non-empty string")
    obj = doc.getObject(ref)
    if obj is not None:
        if _is_imported(obj) and not imported:
            raise BimError(
                f"{obj.Name} ({obj.Label}) belongs to an imported IFC file. It is a "
                "fixed shape: it can be read, but not changed"
            )
        return obj
    found = [o for o in doc.getObjectsByLabel(ref) if imported or not _is_imported(o)]
    if len(found) == 1:
        return found[0]
    if found:
        ids = ", ".join(o.Name for o in found[:10])
        raise BimError(f"{ref!r} is not unique; use an id: {ids}")
    raise BimError(f"No object {ref!r} in document {doc.Name!r}")


def _is_imported(obj: Any) -> bool:
    """An object that FreeCAD's IFC importer made from an entity of a file."""
    return "StepId" in obj.PropertiesList and "Class" in obj.PropertiesList


def _type(obj: Any) -> str:
    import Draft

    if _is_imported(obj):
        return "Imported"  # some of them look like normal levels and buildings

    return str(Draft.getType(obj))


def _ifc(obj: Any) -> str | None:
    value = getattr(obj, "IfcType", None)
    if not value or value == "Undefined":
        return None
    return "Ifc" + "".join(str(value).split())


_KINDS = {
    "Wall": "wall",
    "Window": "opening",
    "Structure": "structure",
    "Roof": "roof",
    "Stairs": "stairs",
    "Space": "space",
    "Component": "fixed_shape",
    "PipeConnector": "fitting",
    "Equipment": "equipment",
    "CurtainWall": "curtain_wall",
    "Panel": "panel",
    "Truss": "truss",
    "Frame": "frame",
    "Rebar": "rebar",
}


def _kind(obj: Any) -> str | None:
    """Kind of a building element, or None for helpers and containers."""
    if _is_imported(obj):
        return None
    kind = _KINDS.get(_type(obj))
    if _type(obj) == "Pipe":  # stair railings are pipes too
        return "other" if _ifc(obj) == "IfcRailing" else "pipe"
    if kind is None and _is_container(obj) is None and _ifc(obj):
        return "other"
    return kind


def _is_container(obj: Any) -> str | None:
    kind = _type(obj)
    if kind in ("Site", "Project"):
        return kind.lower()
    if kind in ("Building", "Floor", "BuildingPart"):
        ifc = _ifc(obj)
        if ifc == "IfcBuildingStorey" or kind == "Floor":
            return "level"
        if ifc == "IfcBuilding" or kind == "Building":
            return "building"
        return "part"
    return None


def _elements(doc: Any) -> list[Any]:
    return [o for o in doc.Objects if _kind(o)]


def _levels(doc: Any) -> list[Any]:
    found = [o for o in doc.Objects if _is_container(o) == "level"]
    return sorted(found, key=_elevation)


def _elevation(level: Any) -> float:
    return float(level.Placement.Base.z)


def _level_height(level: Any) -> float:
    height = float(getattr(level, "Height", 0) or 0)
    return height if height > 0 else 3000.0


def _level(doc: Any, ref: Any) -> Any:
    """The named level, or the only one."""
    levels = _levels(doc)
    if ref:
        level = _find(doc, ref)
        if _is_container(level) != "level":
            raise BimError(f"{ref!r} is not a level")
        return level
    if len(levels) == 1:
        return levels[0]
    if not levels:
        raise BimError("The document has no level; use bim_create_project first")
    names = ", ".join(f"{o.Name} ({o.Label})" for o in levels)
    raise BimError(f"Several levels exist; pass one of: {names}")


def _parent(obj: Any) -> Any:
    """The spatial container that holds an object."""
    for other in obj.InList:
        if _is_container(other) and obj in getattr(other, "Group", []):
            return other
    return None


def _level_of(obj: Any) -> Any:
    seen: set[str] = set()
    current = obj
    while current is not None and current.Name not in seen:
        seen.add(current.Name)
        if _is_container(current) == "level":
            return current
        hosts = getattr(current, "Hosts", None) if _type(current) == "Window" else None
        current = hosts[0] if hosts else _parent(current)
    return None


def _assign(obj: Any, level: Any) -> None:
    old = _parent(obj)
    if old is not None and old.Name != level.Name:
        old.removeObject(obj)
    if old is None or old.Name != level.Name:
        level.addObject(obj)


def _hide(obj: Any) -> None:
    if obj is not None and FreeCAD.GuiUp and obj.ViewObject:
        obj.ViewObject.hide()


def _add_property(obj: Any, kind: str, name: str, value: Any) -> None:
    if name not in obj.PropertiesList:
        obj.addProperty(kind, name, PROP_GROUP, "Managed by the BIM MCP tools")
        obj.setEditorMode(name, 2)
    setattr(obj, name, value)


def _set_enum(obj: Any, name: str, value: str) -> None:
    options = obj.getEnumerationsOfProperty(name) or []
    if value not in options:
        raise BimError(f"{name} must be one of: {', '.join(options)}")
    setattr(obj, name, value)


def _predefined(obj: Any, *values: str) -> None:
    """Set the first available predefined type; FreeCAD's default is arbitrary."""
    options = obj.getEnumerationsOfProperty("PredefinedType") or []
    for value in (*values, "NOTDEFINED"):
        if value in options:
            obj.PredefinedType = value
            return


# ---------------------------------------------------------------------------
# Grid references and outlines
# ---------------------------------------------------------------------------

_GRID_REF = re.compile(r"([A-Za-z]+)[-\s]?(\d+)\Z")


def _letters(index: int) -> str:
    text = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        text = chr(65 + rest) + text
    return text


def _grid_points(grid: Any) -> dict[str, Any]:
    """Grid intersections: letters run along Y, numbers along X."""
    points = {}
    for i, x in enumerate(grid.McpGridX):
        for j, y in enumerate(grid.McpGridY):
            points[f"{_letters(j)}{i + 1}"] = grid.McpGridOrigin + V(x, y, 0)
    return points


def _grids(doc: Any) -> list[Any]:
    return [o for o in doc.Objects if "McpGridX" in o.PropertiesList]


def _point(doc: Any, value: Any, what: str = "point") -> Any:
    """Read a plan point: [x, y], or a grid reference such as "B2"."""
    if isinstance(value, str):
        match = _GRID_REF.match(value.strip())
        if match is None:
            raise BimError(f"{what}: {value!r} is not a grid reference such as 'B2'")
        key = match[1].upper() + str(int(match[2]))
        grids = _grids(doc)
        for grid in grids:
            points = _grid_points(grid)
            if key in points:
                return points[key]
        raise BimError(
            f"{what}: no grid intersection {key}" if grids else "There is no grid yet"
        )
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise BimError(f"{what} must be [x, y] or a grid reference")
    return V(_length(value[0], f"{what} x"), _length(value[1], f"{what} y"), 0)


def _signed_area(points: list[Any]) -> float:
    return (
        sum(
            a.x * b.y - b.x * a.y
            for a, b in zip(points, points[1:] + points[:1], strict=True)
        )
        / 2
    )


def _outline(doc: Any, value: Any, what: str = "outline") -> list[Any]:
    """Read a closed outline as counter-clockwise points, without repeats."""
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise BimError(f"{what} needs at least three points")
    points = [_point(doc, p, f"{what}[{i}]") for i, p in enumerate(value)]
    if points[0].distanceToPoint(points[-1]) < TOL:
        points.pop()
    count = len(points)
    if count < 3 or any(
        points[i].distanceToPoint(points[(i + 1) % count]) < TOL for i in range(count)
    ):
        raise BimError(f"{what} has repeated points or fewer than three corners")
    for i in range(count):
        for j in range(i + 2, count):
            if (j + 1) % count != i and _segments_cross(
                points[i], points[i + 1], points[j], points[(j + 1) % count]
            ):
                raise BimError(f"{what} crosses itself")
    area = _signed_area(points)
    if abs(area) < 1e4:
        raise BimError(f"{what} encloses no area")
    return points if area > 0 else points[::-1]


def _segments_cross(a: Any, b: Any, c: Any, d: Any) -> bool:
    def side(p: Any, q: Any, r: Any) -> float:
        return float((q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x))

    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def _wire(points: list[Any], z: float, label: str) -> Any:
    import Draft

    wire = Draft.make_wire([V(p.x, p.y, z) for p in points], closed=True, face=True)
    wire.Label = label
    _hide(wire)
    return wire


def _face(points: list[Any], z: float) -> Any:
    import Part

    corners = [V(p.x, p.y, z) for p in points]
    return Part.Face(Part.makePolygon([*corners, corners[0]]))


# ---------------------------------------------------------------------------
# Walls: axis, body and joints
# ---------------------------------------------------------------------------


class _Axis:
    """Plan geometry of a straight wall in global coordinates."""

    def __init__(self, wall: Any, start: Any, end: Any, z: float) -> None:
        self.wall = wall
        self.start = V(start.x, start.y, 0)
        self.end = V(end.x, end.y, 0)
        self.z = z
        line = self.end - self.start
        self.length = line.Length
        self.dir = line / self.length if self.length else V(1, 0, 0)
        self.normal = V(-self.dir.y, self.dir.x, 0)
        width = float(wall.Width)
        offset = float(getattr(wall, "Offset", 0) or 0)
        # FreeCAD puts a "Left" wall on the right-hand side of its direction.
        self.low, self.high = {
            "Left": (-width - offset, -offset),
            "Right": (offset, width + offset),
        }.get(wall.Align, (-width / 2, width / 2))

    @property
    def middle(self) -> float:
        return (self.low + self.high) / 2

    def along(self, point: Any) -> float:
        return float((point - self.start).dot(self.dir))

    def across(self, point: Any) -> float:
        return float((point - self.start).dot(self.normal))


def _base_points(wall: Any) -> tuple[Any, Any] | None:
    """Local end points of a wall's base line, if it is one straight line."""
    base = wall.Base
    if base is None:
        proxy: Any = getattr(wall, "Proxy", None)
        if not hasattr(proxy, "calc_endpoints") or not float(wall.Length):
            return None
        inverse = wall.Placement.inverse()
        ends = proxy.calc_endpoints(wall)
        if len(ends) != 2:
            return None
        return inverse.multVec(ends[0]), inverse.multVec(ends[1])
    if _type(base) not in ("Wire", "Line") or len(base.Points) != 2:
        return None
    placement = base.Placement
    return placement.multVec(base.Points[0]), placement.multVec(base.Points[1])


def _axis(wall: Any) -> _Axis | None:
    """The intended axis of a wall; None for curved or multi-segment walls."""
    if _type(wall) != "Wall":
        return None
    ends = _base_points(wall)
    if ends is None:
        return None
    start, end = ends
    if "McpStart" in wall.PropertiesList and (
        wall.McpBaseStart.distanceToPoint(start) < 0.01
        and wall.McpBaseEnd.distanceToPoint(end) < 0.01
    ):
        start, end = wall.McpStart, wall.McpEnd
    placement = wall.Placement
    a, b = placement.multVec(start), placement.multVec(end)
    axis = _Axis(wall, a, b, a.z)
    return axis if axis.length > TOL and abs(a.z - b.z) < TOL else None


def _need_axis(wall: Any) -> _Axis:
    if _type(wall) != "Wall":
        raise BimError(f"{wall.Name} is not a wall")
    axis = _axis(wall)
    if axis is None:
        raise BimError(
            f"{wall.Name} is not a single straight wall, so these tools cannot edit it"
        )
    return axis


def _set_axis(wall: Any, start: Any, end: Any, z: float) -> None:
    """Store a new axis and put the untrimmed base line on it."""
    if start.distanceToPoint(end) < 10:
        raise BimError(f"Wall {wall.Label!r} would be shorter than 10 mm")
    inverse = wall.Placement.inverse()
    a = inverse.multVec(V(start.x, start.y, z))
    b = inverse.multVec(V(end.x, end.y, z))
    _add_property(wall, "App::PropertyVector", "McpStart", a)
    _add_property(wall, "App::PropertyVector", "McpEnd", b)
    _set_base(wall, a, b)


def _set_base(wall: Any, a: Any, b: Any) -> None:
    """Write the (local) base line and remember it to detect manual edits."""
    import Draft

    if wall.Base is None:
        line = Draft.make_line(a, b)
        line.Label = f"{wall.Label} axis"
        wall.Base = line
        _hide(line)
    else:
        line = wall.Base
        if not line.Placement.isIdentity():
            line.Placement = FreeCAD.Placement()
        if (
            line.Points[0].distanceToPoint(a) > 1e-6
            or line.Points[1].distanceToPoint(b) > 1e-6
        ):
            line.Points = [a, b]
    _add_property(wall, "App::PropertyVector", "McpBaseStart", a)
    _add_property(wall, "App::PropertyVector", "McpBaseEnd", b)


def _level_axes(level: Any) -> list[_Axis]:
    walls = [o for o in level.Group if _type(o) == "Wall"]
    return [axis for axis in map(_axis, walls) if axis is not None]


def _reach(axis: _Axis, point: Any, outward: Any, other: _Axis) -> Any:
    """Distances from a wall end to the near and far face of another wall."""
    slope = outward.dot(other.normal)
    if abs(slope) < 0.1:
        return None
    here = other.across(point)
    first, second = (other.low - here) / slope, (other.high - here) / slope
    # A joint at a sharp angle must not eat the wall or grow a long spike.
    limit = 3 * max(axis.high - axis.low, other.high - other.low)
    near, far = min(first, second), max(first, second)
    return max(near, -limit), min(far, limit)


def _end_adjustment(  # noqa: PLR0911
    axis: _Axis, at_start: bool, axes: list[_Axis]
) -> float:
    """How far to extend (+) or shorten (-) one end so that walls just touch."""
    point = axis.start if at_start else axis.end
    outward = axis.dir * (-1 if at_start else 1)
    corner = [
        o
        for o in axes
        if o is not axis
        and min(o.start.distanceToPoint(point), o.end.distanceToPoint(point)) < TOL
    ]
    through = [
        o
        for o in axes
        if o is not axis
        and o not in corner
        and o.low - TOL <= o.across(point) <= o.high + TOL
        and TOL < o.along(point) < o.length - TOL
    ]
    if through:
        reaches = [r for r in (_reach(axis, point, outward, o) for o in through) if r]
        return min((r[0] for r in reaches), default=0.0)
    if not corner:
        return 0.0
    # Lower walls, such as a parapet, end at the corner that the tallest ones make.
    height = max(o.wall.Height.Value for o in (axis, *corner))
    tall = [o for o in (axis, *corner) if o.wall.Height.Value > height - TOL]
    if len(tall) <= len(corner) and any(
        abs(o.dir.dot(tall[0].dir)) < 0.999 for o in tall[1:]
    ):
        if axis not in tall:
            reaches = [r for r in (_reach(axis, point, outward, o) for o in tall) if r]
            return min((r[0] for r in reaches), default=0.0)
        corner = [o for o in tall if o is not axis]
    if any(abs(o.dir.dot(axis.dir)) > 0.999 for o in corner):
        return 0.0  # the wall continues straight on
    for i, first in enumerate(corner):
        pair = [o for o in corner[i + 1 :] if abs(o.dir.dot(first.dir)) > 0.999]
        if pair:
            reaches = [
                r
                for r in (_reach(axis, point, outward, o) for o in (first, *pair))
                if r
            ]
            return min((r[0] for r in reaches), default=0.0)

    def rank(item: _Axis) -> tuple[float, int]:
        return (-(item.high - item.low), item.wall.ID)

    ordered = sorted([axis, *corner], key=rank)
    if ordered[0] is axis:
        reach = _reach(axis, point, outward, ordered[1])
        return reach[1] if reach else 0.0
    before = ordered[: ordered.index(axis)]
    reaches = [r for r in (_reach(axis, point, outward, o) for o in before) if r]
    return min((r[0] for r in reaches), default=0.0)


def _join_level(level: Any) -> None:
    """Trim or extend the walls of a level so that joints do not overlap."""
    axes = _level_axes(level)
    for axis in axes:
        wall = axis.wall
        if "McpStart" not in wall.PropertiesList:
            continue  # drawn by hand; join others to it but leave it alone
        start = axis.start - axis.dir * _end_adjustment(axis, True, axes)
        end = axis.end + axis.dir * _end_adjustment(axis, False, axes)
        if (end - start).dot(axis.dir) < 1:
            raise BimError(
                f"Wall {wall.Label!r} is too short to fit between the walls it meets"
            )
        inverse = wall.Placement.inverse()
        # Keep the intended axis even when it was just replaced by a manual edit.
        wall.McpStart = inverse.multVec(V(axis.start.x, axis.start.y, axis.z))
        wall.McpEnd = inverse.multVec(V(axis.end.x, axis.end.y, axis.z))
        _set_base(
            wall,
            inverse.multVec(V(start.x, start.y, axis.z)),
            inverse.multVec(V(end.x, end.y, axis.z)),
        )


def _trimmed(axis: _Axis) -> tuple[Any, Any]:
    """Global plan ends of the wall body."""
    ends = _base_points(axis.wall)
    if ends is None:  # pragma: no cover - axis exists only with a base line
        return axis.start, axis.end
    a, b = (axis.wall.Placement.multVec(p) for p in ends)
    return V(a.x, a.y, 0), V(b.x, b.y, 0)


def _footprint(axis: _Axis) -> list[Any]:
    a, b = _trimmed(axis)
    low, high = axis.normal * axis.low, axis.normal * axis.high
    return [a + low, b + low, b + high, a + high]


def _new_wall(
    doc: Any,
    level: Any,
    start: Any,
    end: Any,
    *,
    thickness: float,
    height: float,
    align: str,
    name: str | None,
) -> Any:
    import Arch

    if start.distanceToPoint(end) < 10:
        raise BimError("A wall must be at least 10 mm long")
    if align not in ("Center", "Left", "Right"):
        raise BimError("align must be Center, Left or Right")
    count = sum(1 for o in doc.Objects if _type(o) == "Wall") + 1
    wall = Arch.makeWall(None, height=height, width=thickness, align=align)
    wall.Label = name or f"Wall {count:02d}"
    _set_axis(wall, start, end, _elevation(level))
    _predefined(wall, "STANDARD", "SOLIDWALL")
    _assign(wall, level)
    return wall


@_operation("create_walls", changes=True)
def create_walls(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create straight walls from segments, a polyline or a closed outline."""
    level = _level(doc, args.get("level"))
    thickness = _positive(args.get("thickness", 200), "thickness")
    height = _positive(args.get("height") or _level_height(level), "height")
    align = args.get("align", "Center")
    given = [k for k in ("walls", "outline", "path") if args.get(k)]
    if len(given) != 1:
        raise BimError("Pass exactly one of walls, outline or path")
    segments: list[dict[str, Any]] = []
    if given[0] == "walls":
        for i, item in enumerate(args["walls"]):
            if not isinstance(item, dict) or "start" not in item or "end" not in item:
                raise BimError(f"walls[{i}] needs start and end")
            segments.append(
                {
                    **item,
                    "start": _point(doc, item["start"], f"walls[{i}].start"),
                    "end": _point(doc, item["end"], f"walls[{i}].end"),
                }
            )
    else:
        if given[0] == "outline":
            points = _outline(doc, args["outline"])
            points.append(points[0])
        else:
            points = [_point(doc, p, f"path[{i}]") for i, p in enumerate(args["path"])]
        segments = [{"start": a, "end": b} for a, b in itertools.pairwise(points)]
    existing = _level_axes(level)
    created = []
    for item in segments:
        wall = _new_wall(
            doc,
            level,
            item["start"],
            item["end"],
            thickness=_positive(item.get("thickness", thickness), "thickness"),
            height=_positive(item.get("height", height), "height"),
            align=item.get("align", align),
            name=item.get("name"),
        )
        axis = _need_axis(wall)
        for other in existing:
            _refuse_duplicate(axis, other)
        existing.append(axis)
        created.append(wall)
    _join_level(level)
    doc.recompute()
    warnings = [
        f"{a.wall.Name} and {b.wall.Name} cross and overlap there; "
        "end one of them at the other"
        for i, a in enumerate(existing)
        for b in existing[i + 1 :]
        if (a.wall in created or b.wall in created)
        and _segments_cross(a.start, a.end, b.start, b.end)
    ]
    return {"walls": [_describe(w) for w in created], "warnings": warnings}


def _refuse_duplicate(axis: _Axis, other: _Axis) -> None:
    """Two walls on the same line that share more than a point are an error."""
    if abs(axis.dir.dot(other.dir)) < 0.9999 or abs(other.across(axis.start)) > TOL:
        return
    a, b = sorted((other.along(axis.start), other.along(axis.end)))
    if min(b, other.length) - max(a, 0) > TOL:
        raise BimError(
            f"Wall {axis.wall.Label!r} would lie on top of {other.wall.Name} "
            f"({other.wall.Label})"
        )


def _openings_of(wall: Any) -> list[Any]:
    return [
        o
        for o in wall.InList
        if _type(o) == "Window" and wall in (getattr(o, "Hosts", None) or [])
    ]


def _opening_info(opening: Any, axis: _Axis) -> dict[str, float]:
    """Read an opening's position in its wall back from its placement."""
    width = float(opening.Width)
    base = opening.Base.Placement if opening.Base else FreeCAD.Placement()
    placement = opening.Placement.multiply(base)
    corners = [placement.multVec(V(x, 0, 0)) for x in (0, width)]
    return {
        "offset": min(axis.along(V(c.x, c.y, 0)) for c in corners),
        "sill": corners[0].z - axis.z,
        "width": width,
        "height": float(opening.Height),
    }


def _place_opening(opening: Any, axis: _Axis, offset: float, sill: float) -> None:
    """Put an opening in its wall, centred in the thickness."""
    frame = float(getattr(opening, "McpFrame", 60))
    up = V(0, 0, 1)
    origin = (
        axis.start
        + axis.dir * offset
        + axis.normal * (axis.middle - frame / 2)
        + up * (axis.z + sill)
    )
    rotation = FreeCAD.Rotation(axis.dir, up, axis.dir.cross(up), "XYZ")
    target = FreeCAD.Placement(origin, rotation)
    if opening.Base:
        opening.Base.Placement = opening.Placement.inverse().multiply(target)
    else:
        opening.Placement = target


# A wall that ends at a sloped roof is as high as the ridge and FreeCAD cuts it
# at the roof's underside. "McpHeight" keeps the height it had before.


def _roof_of(wall: Any) -> Any:
    """The sloped roof that cuts a wall, or None."""
    cuts = getattr(wall, "Subtractions", None) or []
    return next((o for o in cuts if _type(o) == "Roof"), None)


def _own_height(wall: Any) -> float:
    """Height of a wall without the part that was added up to a roof."""
    return float(getattr(wall, "McpHeight", 0) or 0) or float(wall.Height)


def _above_roof(roof: Any) -> Any:
    """Everything from the underside of a roof upwards."""
    space = roof.Proxy.getSubVolume(roof)
    if space is None or space.isNull() or not space.Solids:
        raise BimError(f"{roof.Name} ({roof.Label}) has no slope that walls can meet")
    return space


def _release_wall(wall: Any) -> None:
    """Give a wall back its own height and a level top."""
    roof = _roof_of(wall)
    if roof is not None:
        wall.Subtractions = [o for o in wall.Subtractions if o != roof]
    if getattr(wall, "McpHeight", 0):
        wall.Height, wall.McpHeight = wall.McpHeight, 0


def _under_roof(axis: _Axis, roof: Any) -> bool:
    """Whether a roof covers the whole wall in plan."""
    face = _face(_footprint(axis), roof.Shape.BoundBox.ZMax + 1000)
    return face.cut(_above_roof(roof)).Area < 5 * float(axis.wall.Width)


def _fit_wall(axis: _Axis, roof: Any) -> bool:
    """Let a wall end at the underside of a roof. False if nothing changed."""
    wall, height = axis.wall, roof.Shape.BoundBox.ZMax - axis.z
    if height < 10:
        raise BimError(f"Wall {wall.Name} ({wall.Label}) is above {roof.Name}")
    if _roof_of(wall) == roof and abs(float(wall.Height) - height) < 0.01:
        return False
    own = _own_height(wall)
    _release_wall(wall)
    _add_property(wall, "App::PropertyLength", "McpHeight", own)
    wall.Height = height
    wall.Subtractions = [*wall.Subtractions, roof]
    return True


def _meets_roof(axis: _Axis, info: dict[str, float], roof: Any) -> bool:
    """Whether an opening reaches into or above the roof over its wall."""
    left, right = info["offset"], info["offset"] + info["width"]
    points = [
        axis.start + axis.dir * along + axis.normal * across
        for along, across in (
            (left, axis.low),
            (right, axis.low),
            (right, axis.high),
            (left, axis.high),
        )
    ]
    body = _face(points, axis.z + info["sill"]).extrude(V(0, 0, info["height"]))
    return float(body.common(_above_roof(roof)).Volume) > 1000


def _refit_walls(doc: Any) -> list[str]:
    """Keep walls and the roofs they end at together after a change."""
    warnings, changed = [], False
    for wall in [o for o in doc.Objects if _type(o) == "Wall"]:
        roof, name = _roof_of(wall), f"{wall.Name} ({wall.Label})"
        if roof is None or not getattr(wall, "McpHeight", 0):
            if getattr(wall, "McpHeight", 0):  # the roof was deleted
                _release_wall(wall)
                changed = True
            continue
        axis = _need_axis(wall)
        if not _under_roof(axis, roof):
            warnings.append(
                f"Wall {name} is no longer completely under {roof.Name}, so it has "
                "its own height again"
            )
            _release_wall(wall)
            changed = True
            continue
        changed = _fit_wall(axis, roof) or changed
        warnings += [
            f"{o.Name} ({o.Label}) in wall {name} reaches into {roof.Name}; make it "
            "lower or move it"
            for o in _openings_of(wall)
            if _meets_roof(axis, _opening_info(o, axis), roof)
        ]
    if changed:
        doc.recompute()
    return warnings


def _outer_axes(level: Any) -> list[_Axis]:
    """Walls that have a side on the outline of the level."""
    outline = _walls_outline(level)
    edges = [(p, outline[(i + 1) % len(outline)]) for i, p in enumerate(outline)]

    def outside(axis: _Axis) -> bool:
        first, last = sorted(axis.along(p) for p in _trimmed(axis))
        for a, b in edges:
            low, high = sorted((axis.along(a), axis.along(b)))
            if min(high, last) - max(low, first) > axis.high - axis.low and any(
                abs(axis.across(a) - side) < TOL and abs(axis.across(b) - side) < TOL
                for side in (axis.low, axis.high)
            ):
                return True
        return False

    return [axis for axis in _level_axes(level) if outside(axis)]


def _fit_outer_walls(level: Any, roof: Any) -> list[Any]:
    """Fit the outer walls under a roof that are high enough to meet it."""
    lowest = _above_roof(roof).BoundBox.ZMin
    axes = [
        axis
        for axis in _outer_axes(level)
        if axis.z + _own_height(axis.wall) > lowest - TOL and _under_roof(axis, roof)
    ]
    for axis in axes:
        _fit_wall(axis, roof)
    return [axis.wall for axis in axes]


def _check_opening(axis: _Axis, info: dict[str, float], ignore: Any = None) -> None:
    """Refuse an opening that leaves the wall or overlaps another one."""
    a, b = _trimmed(axis)
    first, last = axis.along(a), axis.along(b)
    height = float(axis.wall.Height)
    left, right = info["offset"], info["offset"] + info["width"]
    if left < first - TOL or right > last + TOL:
        raise BimError(
            f"The opening needs {left:.0f} to {right:.0f} mm along wall "
            f"{axis.wall.Name} ({axis.wall.Label}), but only {max(first, 0):.0f} to "
            f"{last:.0f} mm is available"
        )
    if info["sill"] < -TOL or info["sill"] + info["height"] > height + TOL:
        raise BimError(
            f"The opening reaches from {info['sill']:.0f} to "
            f"{info['sill'] + info['height']:.0f} mm, but the wall is {height:.0f} mm high"
        )
    roof = _roof_of(axis.wall)
    if roof is not None and _meets_roof(axis, info, roof):
        raise BimError(
            f"The opening reaches into {roof.Name} ({roof.Label}), where wall "
            f"{axis.wall.Name} ends; make it lower or move it towards the ridge"
        )
    taken = []
    clash = False
    for other in _openings_of(axis.wall):
        if other == ignore:
            continue
        item = _opening_info(other, axis)
        taken.append((item["offset"], item["offset"] + item["width"]))
        clash = clash or (
            left < item["offset"] + item["width"] - TOL
            and right > item["offset"] + TOL
            and info["sill"] < item["sill"] + item["height"] - TOL
            and info["sill"] + info["height"] > item["sill"] + TOL
        )
    if clash:
        free, position = [], max(first, 0.0)
        for start, end in [*sorted(taken), (last, last)]:
            if start - position > 1:
                free.append(f"{position:.0f}-{start:.0f}")
            position = max(position, end)
        raise BimError(
            f"The opening overlaps another one in wall {axis.wall.Name}. "
            f"Free along the wall (mm): {', '.join(free) or 'nothing'}"
        )


def _move_axes(
    doc: Any,
    moves: dict[str, tuple[Any, Any]],
    *,
    connected: bool,
    rigid: bool = False,
) -> None:
    """Give walls new axes, take connected walls along and keep openings.

    ``moves`` maps wall names to new plan end points. ``rigid`` keeps openings
    at the same distance from the wall start instead of the same place.
    """
    walls = [_need_axis(doc.getObject(n)) for n in moves]
    levels = {lvl.Name: lvl for lvl in (_level_of(a.wall) for a in walls) if lvl}
    axes = {a.wall.Name: a for level in levels.values() for a in _level_axes(level)} | {
        a.wall.Name: a for a in walls
    }
    kept = {
        name: [(o, _opening_info(o, axis)) for o in _openings_of(axis.wall)]
        for name, axis in axes.items()
    }
    result = {n: [a.start, a.end] for n, a in axes.items()}
    for name, ends in moves.items():
        result[name] = list(ends)
    if connected:
        for name, (new_start, new_end) in moves.items():
            old = axes[name]
            level = _level_of(old.wall)
            for other_name, other in axes.items():
                if other_name in moves or _level_of(other.wall) != level:
                    continue
                for index, point in enumerate((other.start, other.end)):
                    target = _follow(old, new_start, new_end, other, point)
                    if target is not None:
                        result[other_name][index] = target
    for name, (start, end) in result.items():
        axis = axes[name]
        if (
            start.distanceToPoint(axis.start) < 1e-6
            and end.distanceToPoint(axis.end) < 1e-6
        ):
            continue
        if (end - start).dot(axis.dir) < 0 and name not in moves:
            raise BimError(f"The change would turn wall {name} around")
        _set_axis(axis.wall, start, end, axis.z)
    for level in levels.values():
        _join_level(level)
    # Axes and openings are read from properties, so one recompute at the end is
    # enough. It is by far the slowest step and blocks FreeCAD's window.
    for name, items in kept.items():
        if not items:
            continue
        axis = _need_axis(doc.getObject(name))
        old = axes[name]
        for opening, info in items:
            offset = info["offset"]
            if not rigid:
                offset = axis.along(old.start + old.dir * offset)
            _place_opening(opening, axis, offset, info["sill"])
            try:
                _check_opening(axis, {**info, "offset": offset}, ignore=opening)
            except BimError as error:
                raise BimError(
                    f"{opening.Label} ({opening.Name}) no longer fits after this "
                    f"change; move or resize it first. {error}"
                ) from error
    doc.recompute()


def _follow(
    old: _Axis, new_start: Any, new_end: Any, other: _Axis, point: Any
) -> Any | None:
    """Where the end of a connected wall goes when ``old`` moves."""
    moved = None
    if point.distanceToPoint(old.start) < TOL:
        moved = new_start
    elif point.distanceToPoint(old.end) < TOL:
        moved = new_end
    elif (
        old.low - TOL <= old.across(point) <= old.high + TOL
        and 0 < old.along(point) < old.length
    ):
        line = new_end - new_start
        cross = other.dir.x * line.y - other.dir.y * line.x
        if abs(cross) < 1e-6:
            return None
        gap = new_start - point
        moved = point + other.dir * ((gap.x * line.y - gap.y * line.x) / cross)
    if moved is None or moved.distanceToPoint(point) < 1e-6:
        return None
    if abs(other.dir.dot(old.dir)) > 0.999 and abs(other.across(moved)) > TOL:
        raise BimError(
            f"Wall {other.wall.Name} ({other.wall.Label}) continues in line with the "
            "moved wall and would become crooked. Move both walls in one call, or "
            "set move_connected to false"
        )
    return moved


@_operation("update_wall", changes=True)
def update_wall(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Change a wall in place."""
    wall = _find(doc, args.get("id"))
    axis = _need_axis(wall)
    _check_revision(wall, args.get("expected_revision"))
    if "thickness" in args:
        wall.Width = _positive(args["thickness"], "thickness")
    if "height" in args:
        height = _positive(args["height"], "height")
        _release_wall(wall)  # a wall with a height of its own ends below the roof
        wall.Height = height
    if "align" in args:
        _set_enum(wall, "Align", args["align"])
    if args.get("name"):
        wall.Label = str(args["name"])
    start, end = axis.start, axis.end
    if "start" in args:
        start = _point(doc, args["start"], "start")
    if "end" in args:
        end = _point(doc, args["end"], "end")
    if "length" in args:
        if "end" in args:
            raise BimError("Pass length or end, not both")
        direction = (end - start) / max(end.distanceToPoint(start), 1e-9)
        end = start + direction * _positive(args["length"], "length")
    if "start" in args or "end" in args or "length" in args:
        _move_axes(
            doc,
            {wall.Name: (start, end)},
            connected=bool(args.get("move_connected", True)),
        )
    else:
        _rejoin(doc, [axis])
    return {"wall": _describe(wall)}


def _rejoin(doc: Any, axes: list[_Axis]) -> None:
    """Join walls again after a new thickness or height, with one recompute."""
    infos = [
        (axis.wall, o, _opening_info(o, axis))
        for axis in axes
        for o in _openings_of(axis.wall)
    ]
    levels = {}
    for axis in axes:
        level = _level_of(axis.wall)
        if level:
            if "McpStart" not in axis.wall.PropertiesList:
                _set_axis(axis.wall, axis.start, axis.end, axis.z)
            levels[level.Name] = level
    for level in levels.values():
        _join_level(level)
    doc.recompute()
    for wall, opening, info in infos:
        axis = _need_axis(wall)
        _place_opening(opening, axis, info["offset"], info["sill"])
        _check_opening(axis, info, ignore=opening)
    doc.recompute()


@_operation("move_walls", changes=True)
def move_walls(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Move one or more walls sideways; walls that touch them follow."""
    vector = _point(doc, args.get("vector"), "vector")
    names = args.get("ids") or []
    if not names:
        raise BimError("Pass the ids of the walls to move")
    axes = [_need_axis(_find(doc, n)) for n in names]
    _move_axes(
        doc,
        {a.wall.Name: (a.start + vector, a.end + vector) for a in axes},
        connected=bool(args.get("move_connected", True)),
        rigid=True,
    )
    return {"walls": [_describe(a.wall) for a in axes]}


# ---------------------------------------------------------------------------
# Doors, windows and openings
# ---------------------------------------------------------------------------

_DEFAULT_PRESETS = {
    "door": "Simple door",
    "window": "Open 1-pane",
    "opening": "Opening only",
}
_DEFAULT_SIZES = {
    "door": (900.0, 2100.0, 0.0),
    "window": (1200.0, 1200.0, 900.0),
    "opening": (900.0, 2100.0, 0.0),
}


def _opening_offset(args: dict[str, Any], axis: _Axis, width: float) -> float | None:
    """Offset of the near edge from the wall start."""
    if "offset" in args:
        return _length(args["offset"], "offset")
    if "center" in args:
        value = args["center"]
        if value == "middle":
            a, b = _trimmed(axis)
            return (axis.along(a) + axis.along(b)) / 2 - width / 2
        return _length(value, "center") - width / 2
    return None


@_operation("add_opening", changes=True)
def add_opening(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Add a door, window or plain opening to a wall."""
    import Arch

    kind = args.get("kind", "window")
    if kind not in _DEFAULT_PRESETS:
        raise BimError("kind must be door, window or opening")
    wall = _find(doc, args.get("wall"))
    axis = _need_axis(wall)
    default_width, default_height, default_sill = _DEFAULT_SIZES[kind]
    width = _length(args.get("width", default_width), "width", minimum=200)
    height = _length(args.get("height", default_height), "height", minimum=200)
    sill = _length(args.get("sill", default_sill), "sill")
    offset = _opening_offset(args, axis, width)
    if offset is None:
        raise BimError("Pass offset (edge) or center (middle) along the wall")
    _check_opening(
        axis, {"offset": offset, "sill": sill, "width": width, "height": height}
    )
    preset = args.get("preset") or _DEFAULT_PRESETS[kind]
    if preset not in Arch.WindowPresets:
        raise BimError(f"preset must be one of: {', '.join(Arch.WindowPresets)}")
    frame = min(60.0, float(wall.Width))
    before = {o.Name for o in doc.Objects}
    opening = Arch.makeWindowPreset(
        preset,
        width=width,
        height=height,
        h1=50,
        h2=50,
        h3=50,
        w1=frame,
        w2=frame,
        o1=0,
        o2=0,
        placement=FreeCAD.Placement(),
    )
    if opening is None:
        raise BimError(f"FreeCAD could not create the preset {preset!r}")
    _add_property(opening, "App::PropertyFloat", "McpFrame", frame)
    _set_enum(
        opening,
        "IfcType",
        {"door": "Door", "window": "Window", "opening": "Opening Element"}[kind],
    )
    _predefined(opening, {"door": "DOOR", "window": "WINDOW"}.get(kind, "OPENING"))
    count = sum(1 for o in doc.Objects if _ifc(o) == _ifc(opening))
    opening.Label = args.get("name") or f"{kind.capitalize()} {count:02d}"
    if opening.Base:
        opening.Base.Label = f"{opening.Label} sketch"
        _hide(opening.Base)
    opening.Hosts = [wall]
    _place_opening(opening, axis, offset, sill)
    doc.recompute()
    helpers = {o.Name for o in doc.Objects} - before - {opening.Name}
    return {"opening": _describe(opening), "helper_objects": sorted(helpers)}


@_operation("update_opening", changes=True)
def update_opening(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Resize an opening, slide it along its wall or move it to another wall."""
    opening = _find(doc, args.get("id"))
    if _type(opening) != "Window":
        raise BimError(f"{opening.Name} is not a door, window or opening")
    _check_revision(opening, args.get("expected_revision"))
    hosts = opening.Hosts or []
    if not hosts:
        raise BimError(f"{opening.Name} is not hosted by a wall")
    info = _opening_info(opening, _need_axis(hosts[0]))
    wall = _find(doc, args["wall"]) if args.get("wall") else hosts[0]
    axis = _need_axis(wall)
    middle = info["offset"] + info["width"] / 2
    if "width" in args:
        info["width"] = _length(args["width"], "width", minimum=200)
        info["offset"] = middle - info["width"] / 2  # grow around the middle
    if "height" in args:
        info["height"] = _length(args["height"], "height", minimum=200)
    if "sill" in args:
        info["sill"] = _length(args["sill"], "sill")
    offset = _opening_offset(args, axis, info["width"])
    if offset is not None:
        info["offset"] = offset
    _check_opening(axis, info, ignore=opening)
    if wall != hosts[0]:
        opening.Hosts = [wall]
        hosts[0].touch()
    opening.Width = info["width"]
    opening.Height = info["height"]
    if args.get("name"):
        opening.Label = str(args["name"])
    _place_opening(opening, axis, info["offset"], info["sill"])
    wall.touch()
    doc.recompute()
    return {"opening": _describe(opening)}


# ---------------------------------------------------------------------------
# Project, buildings and levels
# ---------------------------------------------------------------------------


def _new_level(name: str, elevation: float, height: float) -> Any:
    import Arch

    level = Arch.makeFloor(name=name)
    level.Label = name
    level.Height = height
    level.Placement.Base = V(0, 0, elevation)
    return level


@_operation("create_project", changes=True)
def create_project(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create project, site, building and levels."""
    import Arch

    if any(_is_container(o) == "project" for o in doc.Objects):
        raise BimError("The document already has a project; use bim_add_level")
    specs = args.get("levels") or [{"name": "Ground floor"}]
    levels, elevation = [], 0.0
    for i, item in enumerate(specs):
        height = _positive(item.get("height", 3000), f"levels[{i}].height")
        elevation = _length(item.get("elevation", elevation), f"levels[{i}].elevation")
        levels.append(
            _new_level(str(item.get("name") or f"Level {i}"), elevation, height)
        )
        elevation += height
    building = Arch.makeBuilding(name=str(args.get("building") or "Building"))
    building.Label = str(args.get("building") or "Building")
    for level in levels:
        building.addObject(level)
    site = Arch.makeSite(name=str(args.get("site") or "Site"))
    site.Label = str(args.get("site") or "Site")
    site.addObject(building)
    project = Arch.makeProject(name=str(args.get("name") or doc.Label))
    project.Label = str(args.get("name") or doc.Label)
    project.addObject(site)
    doc.recompute()
    return get_structure(doc, {})


@_operation("add_level", changes=True)
def add_level(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Add a level, on top of the highest one by default."""
    levels = _levels(doc)
    elevation = _elevation(levels[-1]) + _level_height(levels[-1]) if levels else 0.0
    elevation = _length(args.get("elevation", elevation), "elevation")
    for other in levels:
        if abs(_elevation(other) - elevation) < TOL:
            raise BimError(f"Level {other.Label!r} is already at {elevation:.0f} mm")
    level = _new_level(
        str(args.get("name") or f"Level {len(levels)}"),
        elevation,
        _positive(args.get("height", 3000), "height"),
    )
    buildings = [o for o in doc.Objects if _is_container(o) == "building"]
    if args.get("building"):
        buildings = [_find(doc, args["building"])]
    if len(buildings) != 1:
        raise BimError("Create a project first, or name the building")
    buildings[0].addObject(level)
    doc.recompute()
    return {"level": _describe_level(level)}


@_operation("update_level", changes=True)
def update_level(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Rename a level or change its elevation or height."""
    level = _level(doc, args.get("id"))
    if args.get("name"):
        level.Label = str(args["name"])
    old_height = _level_height(level)
    if "height" in args:
        level.Height = _positive(args["height"], "height")
        if args.get("resize_walls", True):
            for obj in level.Group:
                if _type(obj) == "Wall" and abs(_own_height(obj) - old_height) < TOL:
                    fitted = bool(getattr(obj, "McpHeight", 0))
                    setattr(obj, "McpHeight" if fitted else "Height", level.Height)
                elif _type(obj) == "Roof" or getattr(obj, "McpKind", "") == "roof":
                    # A roof that lies on the walls goes up and down with them.
                    if getattr(obj, "McpOutline", ""):
                        bottom = json.loads(obj.McpOutline)["z"] - float(obj.Height)
                    elif hasattr(obj.Base, "Points"):
                        bottom = obj.Base.Placement.multVec(obj.Base.Points[0]).z
                    else:
                        continue
                    if abs(bottom - _elevation(level) - old_height) < TOL:
                        change = float(level.Height) - old_height
                        _translate(obj, V(0, 0, change))
    if "elevation" in args:
        shift = _length(args["elevation"], "elevation") - _elevation(level)
        before = {
            o.Name: o.Shape.BoundBox.ZMin
            for o in level.Group
            if hasattr(o, "Shape") and not o.Shape.isNull()
        }
        level.Placement.Base.z += shift
        doc.recompute()
        for name, z in before.items():  # objects that do not follow their level
            obj = doc.getObject(name)
            missing = z + shift - obj.Shape.BoundBox.ZMin
            if abs(missing) > TOL:
                _translate(obj, V(0, 0, missing))
    doc.recompute()
    _refresh_spaces(doc)
    return {"level": _describe_level(level)}


@_operation("assign_to_level", changes=True)
def assign_to_level(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Move elements to another level, by default with their height."""
    level = _level(doc, args.get("level"))
    objects = [_find(doc, n) for n in args.get("ids") or []]
    if not objects:
        raise BimError("Pass the ids of the elements to move")
    touched = {level.Name: level}
    for obj in objects:
        if _type(obj) == "Window":
            raise BimError(f"{obj.Name} belongs to its wall; move the wall instead")
        old = _level_of(obj)
        if old:
            touched[old.Name] = old
        _assign(obj, level)
        if args.get("shift", True) and old:
            _translate(obj, V(0, 0, _elevation(level) - _elevation(old)))
    for item in touched.values():
        _join_level(item)
    doc.recompute()
    return {"level": _describe_level(level), "moved": [o.Name for o in objects]}


# ---------------------------------------------------------------------------
# Slabs, columns, beams, roofs and stairs
# ---------------------------------------------------------------------------


def _wall_faces(level: Any) -> list[Any]:
    """Plan faces of all walls of a level at Z 0."""
    faces = []
    for wall in level.Group:
        if _type(wall) != "Wall":
            continue
        axis = _axis(wall)
        if axis is not None:
            faces.append(_face(_footprint(axis), 0))
            continue
        # Other walls: a section just below the top, above doors and windows.
        with suppress(Exception):
            import Part

            box = wall.Shape.BoundBox
            for wire in wall.Shape.slice(V(0, 0, 1), box.ZMax - 1):
                face = Part.Face(wire)
                face.translate(V(0, 0, -(box.ZMax - 1)))
                faces.append(face)
    return faces


def _union(faces: list[Any]) -> Any:
    first = faces[0]
    return first.multiFuse(faces[1:]).removeSplitter() if len(faces) > 1 else first


def _wire_points(wire: Any) -> list[Any]:
    """Corners of a plan wire, without points in the middle of a straight edge."""
    points = [V(v.Point.x, v.Point.y, 0) for v in wire.OrderedVertexes]
    result = []
    for i, point in enumerate(points):
        a, b = point - points[i - 1], points[(i + 1) % len(points)] - point
        if (
            a.Length > 1e-6
            and b.Length > 1e-6
            and a.cross(b).Length > 1e-6 * (a.Length * b.Length)
        ):
            result.append(point)
    return result if _signed_area(result) > 0 else result[::-1]


def _walls_outline(level: Any) -> list[Any]:
    faces = _wall_faces(level)
    if not faces:
        raise BimError(f"Level {level.Label!r} has no walls to take an outline from")
    outer = max(
        (f.OuterWire for f in _union(faces).Faces),
        key=lambda w: w.BoundBox.DiagonalLength,
    )
    return _wire_points(outer)


def _outline_arg(doc: Any, args: dict[str, Any], level: Any) -> list[Any]:
    value = args.get("outline")
    if value is None or value == "walls":
        return _walls_outline(level)
    return _outline(doc, value)


def _structure(profile: Any, ifc_type: str, label: str, **sizes: float) -> Any:
    import Arch

    obj = Arch.makeStructure(profile, **sizes)
    obj.Label = label
    _set_enum(obj, "IfcType", ifc_type)
    _add_property(obj, "App::PropertyString", "McpKind", ifc_type.lower())
    return obj


def _profile(doc: Any, name: Any) -> Any:
    """A standard profile, such as HEA200, as the base of a column or beam."""
    import Arch
    import ArchProfile

    presets = {str(p[2]).lower(): p for p in ArchProfile.readPresets()}
    wanted = str(name).lower().replace(" ", "")
    found = presets.get(wanted) or presets.get(str(name).lower())
    if found is None:
        near = difflib.get_close_matches(wanted, presets, n=8, cutoff=0.5)
        hint = f"; similar: {', '.join(presets[n][2] for n in near)}" if near else ""
        raise BimError(f"No standard profile {name!r}{hint}")
    base = Arch.makeProfile(found)
    base.Label = f"{found[2]} profile"
    _hide(base)
    doc.recompute([base])
    return base


def _with_profile(doc: Any, name: Any, ifc_type: str, label: str, length: float) -> Any:
    base = _profile(doc, name)
    obj = _structure(base, ifc_type, label, height=length)
    obj.Normal = V(0, 0, 1)
    _add_property(
        obj, "App::PropertyString", "McpProfile", base.Label.removesuffix(" profile")
    )
    return obj


def _change_profile(doc: Any, obj: Any, name: Any) -> None:
    if not getattr(obj, "McpProfile", ""):
        raise BimError(f"{obj.Name} is rectangular; delete it and create it again")
    old, base = obj.Base, _profile(doc, name)
    obj.Base = base
    obj.McpProfile = base.Label.removesuffix(" profile")
    if not old.InList:
        doc.removeObject(old.Name)


def _count_label(doc: Any, ifc: str, word: str, args: dict[str, Any]) -> str:
    count = sum(1 for o in doc.Objects if _ifc(o) == ifc) + 1
    return str(args.get("name") or f"{word} {count:02d}")


def _slab_base(points: list[Any], holes: list[list[Any]], z: float) -> Any:
    outer = _face(points, z)
    for hole in holes:
        inner = _face(hole, z)
        if abs(outer.common(inner).Area - inner.Area) > 1:
            raise BimError("A hole must lie completely inside the outline")
        outer = outer.cut(inner)
    if len(outer.Faces) != 1:
        raise BimError("The holes overlap or split the slab into pieces")
    return outer.Faces[0]


def _slab_shape(slab: Any) -> None:
    """Write a slab's base face from its stored outline."""
    data = json.loads(slab.McpOutline)
    slab.Base.Shape = _slab_base(
        [V(*p) for p in data["outline"]],
        [[V(*p) for p in hole] for hole in data["holes"]],
        data["z"],
    )


def _pack(points: list[Any]) -> list[list[float]]:
    return [[round(p.x, 4), round(p.y, 4), 0.0] for p in points]


def _new_slab(
    doc: Any,
    level: Any,
    points: list[Any],
    holes: list[list[Any]],
    *,
    top: float,
    thickness: float,
    label: str,
    ifc_type: str = "Slab",
) -> Any:
    base = doc.addObject("Part::Feature", "SlabOutline")
    base.Label = f"{label} outline"
    base.Shape = _slab_base(points, holes, top)
    _hide(base)
    slab = _structure(base, ifc_type, label, height=thickness)
    slab.Normal = V(0, 0, -1)
    data = {"outline": _pack(points), "holes": [_pack(h) for h in holes], "z": top}
    _add_property(slab, "App::PropertyString", "McpOutline", json.dumps(data))
    _assign(slab, level)
    return slab


@_operation("create_slab", changes=True)
def create_slab(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a floor slab; its top is at the level by default."""
    level = _level(doc, args.get("level"))
    points = _outline_arg(doc, args, level)
    holes = [
        _outline(doc, h, f"holes[{i}]") for i, h in enumerate(args.get("holes") or [])
    ]
    slab = _new_slab(
        doc,
        level,
        points,
        holes,
        top=_elevation(level) + _length(args.get("top_offset", 0), "top_offset"),
        thickness=_positive(args.get("thickness", 200), "thickness"),
        label=_count_label(doc, "IfcSlab", "Slab", args),
    )
    _predefined(slab, "BASESLAB" if args.get("base_slab") else "FLOOR")
    doc.recompute()
    return {"slab": _describe(slab)}


@_operation("create_column", changes=True)
def create_column(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create rectangular columns at one or more points."""
    level = _level(doc, args.get("level"))
    points = args.get("points") or []
    if not points:
        raise BimError("points needs at least one position")
    result = []
    for i, value in enumerate(points):
        point = _point(doc, value, f"points[{i}]")
        label = _count_label(
            doc, "IfcColumn", "Column", args if len(points) == 1 else {}
        )
        height = _positive(args.get("height") or _level_height(level), "height")
        if args.get("profile"):
            column = _with_profile(doc, args["profile"], "Column", label, height)
        else:
            column = _structure(
                None,
                "Column",
                label,
                length=_positive(args.get("width", 300), "width"),
                width=_positive(args.get("depth", args.get("width", 300)), "depth"),
                height=height,
            )
        column.Placement = FreeCAD.Placement(
            V(point.x, point.y, _elevation(level)),
            FreeCAD.Rotation(V(0, 0, 1), _angle(args.get("rotation", 0), "rotation")),
        )
        _predefined(column, "COLUMN")
        _assign(column, level)
        result.append(column)
    doc.recompute()
    return {"columns": [_describe(c) for c in result]}


@_operation("create_beam", changes=True)
def create_beam(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a rectangular beam; its top is at the level's height by default."""
    level = _level(doc, args.get("level"))
    start = _point(doc, args.get("start"), "start")
    end = _point(doc, args.get("end"), "end")
    if start.distanceToPoint(end) < 10:
        raise BimError("A beam must be at least 10 mm long")
    label = _count_label(doc, "IfcBeam", "Beam", args)
    if args.get("profile"):
        length = start.distanceToPoint(end)
        beam = _with_profile(doc, args["profile"], "Beam", label, length)
    else:
        beam = _structure(
            None,
            "Beam",
            label,
            length=start.distanceToPoint(end),
            width=_positive(args.get("width", 200), "width"),
            height=_positive(args.get("height", 300), "height"),
        )
    top = _length(args.get("top", _level_height(level)), "top")
    _place_beam(beam, start, end, _elevation(level) + top - _beam_depth(beam) / 2)
    _predefined(beam, "BEAM")
    _assign(beam, level)
    doc.recompute()
    return {"beam": _describe(beam)}


def _beam_depth(beam: Any) -> float:
    if getattr(beam, "McpProfile", ""):
        return float(beam.Base.Shape.BoundBox.YLength)
    return float(beam.Height)


def _place_beam(beam: Any, start: Any, end: Any, z: float) -> None:
    if getattr(beam, "McpProfile", ""):
        # The profile lies in the local XY plane and is extruded along local Z.
        along = end - start
        side = V(-along.y, along.x, 0)
        beam.Height = along.Length
        beam.Placement = FreeCAD.Placement(
            V(start.x, start.y, z),
            FreeCAD.Rotation(side, V(0, 0, 1), along, "ZYX"),
        )
        return
    beam.Length = start.distanceToPoint(end)
    beam.Placement = FreeCAD.Placement(
        V(start.x, start.y, z), FreeCAD.Rotation(V(1, 0, 0), end - start)
    )


@_operation("update_structure", changes=True)
def update_structure(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Change a slab, column or beam made with these tools."""
    obj = _find(doc, args.get("id"))
    kind = getattr(obj, "McpKind", "")
    if kind not in ("slab", "roof", "column", "beam"):
        raise BimError(
            f"{obj.Name} was not made by the slab, column or beam tools; "
            "use bim_set_object_properties"
        )
    _check_revision(obj, args.get("expected_revision"))
    allowed = {
        "slab": {"outline", "holes", "thickness", "top_offset"},
        "column": {"point", "width", "depth", "height", "rotation"},
        "beam": {"start", "end", "width", "height", "top"},
    }
    if getattr(obj, "McpProfile", ""):
        allowed["column"] = {"point", "height", "rotation", "profile"}
        allowed["beam"] = {"start", "end", "top", "profile"}
    allowed["roof"] = allowed["slab"]
    given = set(args) - {"id", "expected_revision", "name"}
    if given - allowed[kind]:
        raise BimError(
            f"A {kind} has no {', '.join(sorted(given - allowed[kind]))}; "
            f"it accepts {', '.join(sorted(allowed[kind]))}"
        )
    level = _level_of(obj)
    base_z = _elevation(level) if level else 0.0
    if args.get("name"):
        obj.Label = str(args["name"])
    if kind in ("slab", "roof"):
        data = json.loads(obj.McpOutline)
        if "outline" in args:
            data["outline"] = _pack(_outline_arg(doc, args, level))
        if "holes" in args:
            data["holes"] = [
                _pack(_outline(doc, h, f"holes[{i}]"))
                for i, h in enumerate(args["holes"] or [])
            ]
        if "top_offset" in args:
            data["z"] = (
                base_z
                + _length(args["top_offset"], "top_offset")
                - obj.Placement.Base.z
            )
        if "thickness" in args:
            obj.Height = _positive(args["thickness"], "thickness")
        obj.McpOutline = json.dumps(data)
        _slab_shape(obj)
    elif kind == "column":
        if "profile" in args:
            _change_profile(doc, obj, args["profile"])
        for key, prop in (
            ("width", "Length"),
            ("depth", "Width"),
            ("height", "Height"),
        ):
            if key in args:
                setattr(obj, prop, _positive(args[key], key))
        if "point" in args:
            point = _point(doc, args["point"])
            obj.Placement.Base = V(point.x, point.y, obj.Placement.Base.z)
        if "rotation" in args:
            obj.Placement.Rotation = FreeCAD.Rotation(
                V(0, 0, 1), _angle(args["rotation"], "rotation")
            )
    else:
        start, end = _beam_ends(obj)
        z = obj.Placement.Base.z + _beam_depth(obj) / 2
        if "profile" in args:
            _change_profile(doc, obj, args["profile"])
        if "top" in args:
            z = base_z + _length(args["top"], "top")
        if "width" in args:
            obj.Width = _positive(args["width"], "width")
        if "height" in args:
            obj.Height = _positive(args["height"], "height")
        if "start" in args:
            start = _point(doc, args["start"], "start")
        if "end" in args:
            end = _point(doc, args["end"], "end")
        if start.distanceToPoint(end) < 10:
            raise BimError("A beam must be at least 10 mm long")
        _place_beam(obj, start, end, z - _beam_depth(obj) / 2)
    doc.recompute()
    _fit_rebars(obj)
    return {kind: _describe(obj)}


def _beam_ends(beam: Any) -> tuple[Any, Any]:
    a = beam.Placement.multVec(V(0, 0, 0))
    if getattr(beam, "McpProfile", ""):
        b = beam.Placement.multVec(V(0, 0, float(beam.Height)))
    else:
        b = beam.Placement.multVec(V(float(beam.Length), 0, 0))
    return V(a.x, a.y, 0), V(b.x, b.y, 0)


@_operation("create_roof", changes=True)
def create_roof(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a hip, gable, shed or flat roof over an outline or the walls."""
    import Arch

    level = _level(doc, args.get("level"))
    kind = args.get("kind", "gable")
    points = _outline_arg(doc, args, level)
    thickness = _positive(args.get("thickness", 200), "thickness")
    overhang = _length(args.get("overhang", 300), "overhang", minimum=0)
    bottom = _elevation(level) + _length(args.get("base", _level_height(level)), "base")
    label = _count_label(doc, "IfcRoof", "Roof", args)
    if kind == "flat":
        if overhang:
            points = _offset_outline(points, overhang)
        roof = _new_slab(
            doc,
            level,
            points,
            [],
            top=bottom + thickness,
            thickness=thickness,
            label=label,
            ifc_type="Roof",
        )
        _predefined(roof, "FLAT_ROOF")
        doc.recompute()
        return {"roof": _describe(roof)}
    angle = _angle(args.get("angle", 30), "angle")
    if not 5 <= angle <= 80:
        raise BimError("angle must be between 5 and 80 degrees")
    edges = [points[(i + 1) % len(points)] - p for i, p in enumerate(points)]
    if kind == "hip":
        angles = [angle] * len(points)
        runs = _hip_runs(points)
    elif kind in ("gable", "shed"):
        if len(points) != 4 or any(
            abs(edges[i].dot(edges[(i + 1) % 4])) > 1 for i in range(4)
        ):
            raise BimError(
                f"A {kind} roof needs a rectangular outline; use hip or flat"
            )
        lengths = [e.Length for e in edges]
        ridge = args.get("ridge")
        if ridge not in (None, "x", "y"):
            raise BimError("ridge must be x or y")
        if ridge is None:
            eave = 0 if lengths[0] >= lengths[1] else 1
        else:
            along = V(1, 0, 0) if ridge == "x" else V(0, 1, 0)
            eave = 0 if abs(edges[0].dot(along)) / lengths[0] > 0.7071 else 1
        span = lengths[1 - eave]
        eaves = {eave, eave + 2}
        if kind == "shed":
            low = args.get("low_side")
            if low is not None:
                eave = _side_edge(points, low)
                span = lengths[(eave + 1) % 4]
            eaves = {eave}
        angles = [angle if i in eaves else 90.0 for i in range(4)]
        run = span if kind == "shed" else span / 2
        runs = [run if i in eaves else 0.0 for i in range(4)]
    else:
        raise BimError("kind must be hip, gable, shed or flat")
    base = _wire(points, bottom, f"{label} outline")
    doc.recompute()  # makeRoof reads the outline's shape
    roof = Arch.makeRoof(
        base,
        angles=angles,
        run=runs,
        thickness=[thickness] * len(points),
        overhang=[overhang] * len(points),
        name=label,
    )
    roof.Label = label
    _predefined(
        roof,
        {"hip": "HIP_ROOF", "gable": "GABLE_ROOF", "shed": "SHED_ROOF"}[kind],
    )
    _assign(roof, level)
    doc.recompute()
    if roof.Shape.isNull() or not roof.Shape.isValid() or roof.Shape.Volume < 1:
        raise BimError("FreeCAD could not build this roof; try another kind or outline")
    if kind == "hip":
        # The faces must cover the whole plan, or the roof has a hole or overlap.
        plan = _face(_offset_outline(points, overhang) if overhang else points, 0).Area
        expected = plan * thickness / math.cos(math.radians(angle))
        if abs(roof.Shape.Volume / expected - 1) > 0.02:
            raise BimError(
                "FreeCAD cannot build a hip roof on this outline; use a flat roof, "
                "or one roof for each wing"
            )
    result: dict[str, Any] = {"roof": _describe(roof)}
    if args.get("fit_walls", True) and args.get("outline", "walls") == "walls":
        result["fitted_walls"] = [w.Name for w in _fit_outer_walls(level, roof)]
        doc.recompute()
    return result


@_operation("fit_walls_to_roof", changes=True)
def fit_walls_to_roof(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Raise walls to the underside of a sloped roof and cut them there."""
    roof = _find(doc, args.get("roof"))
    if _type(roof) != "Roof":
        hint = "; walls below a flat roof already meet it" if _kind(roof) else ""
        raise BimError(f"{roof.Name} is not a sloped roof{hint}")
    if args.get("walls"):
        axes = [_need_axis(_find(doc, n)) for n in args["walls"]]
        for axis in axes:
            if not _under_roof(axis, roof):
                raise BimError(
                    f"Wall {axis.wall.Name} ({axis.wall.Label}) is not completely "
                    f"under {roof.Name}"
                )
            _fit_wall(axis, roof)
        walls = [axis.wall for axis in axes]
    else:
        level = _level_of(roof)
        if level is None:
            raise BimError(f"{roof.Name} is on no level; pass the walls")
        walls = _fit_outer_walls(level, roof)
        if not walls:
            raise BimError(
                f"No outer wall of {level.Label} reaches {roof.Name}; pass the walls"
            )
    _rejoin(doc, [_need_axis(w) for w in walls])
    return {"walls": [_describe(w) for w in walls]}


def _hip_runs(points: list[Any]) -> list[float]:
    """Plan length of each roof face: half the width of the wing it covers."""
    count, runs = len(points), []
    for i, a in enumerate(points):
        edge = points[(i + 1) % count] - a
        along, length = edge / edge.Length, edge.Length
        inward = V(-along.y, along.x, 0)
        widths = []
        for j, c in enumerate(points):
            d = points[(j + 1) % count]
            if (d - c).dot(along) >= 0 or (c - a).dot(inward) < TOL:
                continue  # only edges on the other side, running back
            low, high = sorted(((c - a).dot(along), (d - a).dot(along)))
            if min(high, length) - max(low, 0) > TOL:
                widths.append(min((c - a).dot(inward), (d - a).dot(inward)))
        before, after = (
            a - points[i - 1],
            points[(i + 2) % count] - points[(i + 1) % count],
        )
        if before.dot(inward) < 0 < after.dot(inward):
            widths.append(edge.Length)  # the end of a wing
        runs.append(min(widths, default=edge.Length) / 2)
    return runs


_SIDES = {
    "south": V(0, -1, 0),
    "north": V(0, 1, 0),
    "west": V(-1, 0, 0),
    "east": V(1, 0, 0),
}


def _side(value: Any) -> Any:
    if value not in _SIDES:
        raise BimError("The side must be north, south, east or west (north is +Y)")
    return _SIDES[value]


def _side_edge(points: list[Any], side: Any) -> int:
    """Index of the outline edge that faces a side (outline counter-clockwise)."""
    outward = _side(side)
    scores = []
    for i, p in enumerate(points):
        edge = points[(i + 1) % len(points)] - p
        scores.append(V(edge.y, -edge.x, 0).dot(outward) / edge.Length)
    return scores.index(max(scores))


def _offset_outline(points: list[Any], distance: float) -> list[Any]:
    """Grow a counter-clockwise outline outwards with sharp corners."""
    count, result = len(points), []
    for i, point in enumerate(points):
        a = point - points[i - 1]
        b = points[(i + 1) % count] - point
        n1 = V(a.y, -a.x, 0) / a.Length
        n2 = V(b.y, -b.x, 0) / b.Length
        middle = n1 + n2
        result.append(point + middle * (distance * 2 / middle.dot(middle)))
    return result


# ---------------------------------------------------------------------------
# Pipes, equipment and advanced structure
# ---------------------------------------------------------------------------

# What each tool makes. These are the IFC classes that the export writes.
_CLASSES = {
    "create_pipe": "IfcPipeSegment and IfcPipeFitting, or IfcDuctSegment and IfcDuctFitting",
    "create_equipment": "the class you pass, such as IfcSanitaryTerminal or IfcBoiler",
    "create_curtain_wall": "IfcCurtainWall",
    "create_panel": "IfcPlate",
    "create_truss": "IfcElementAssembly",
    "create_frame": "IfcMember",
    "create_rebar": "IfcReinforcingBar",
}


def _path(doc: Any, value: Any, level: Any) -> list[Any]:
    """Points [x, y] or [x, y, z above the level], in global coordinates."""
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise BimError("path needs at least two points [x, y, z]")
    points = []
    for i, item in enumerate(value):
        z = 0.0
        if isinstance(item, (list, tuple)) and len(item) == 3:
            z = _length(item[2], f"path[{i}] z")
            item = list(item[:2])  # noqa: PLW2901
        point = _point(doc, item, f"path[{i}]")
        points.append(V(point.x, point.y, _elevation(level) + z))
        if i and points[i].distanceToPoint(points[i - 1]) < 1:
            raise BimError(f"path[{i}] is the same point as the one before it")
    return points


def _line(points: list[Any], label: str, *, closed: bool = False) -> Any:
    """A hidden wire through points in space, as a base for other objects."""
    import Draft

    wire = Draft.make_wire(points, closed=closed, face=False)
    wire.Label = label
    _hide(wire)
    return wire


def _pipe_ends(pipe: Any) -> tuple[Any, Any] | None:
    points = getattr(pipe.Base, "Points", None) if pipe.Base else None
    if not points:
        return None
    a, b = points[0], points[-1]
    move = pipe.Base.Placement.multVec
    return move(a), move(b)


def _fittings(pipe: Any) -> list[Any]:
    if _type(pipe) != "Pipe":
        return []
    return [o for o in pipe.InList if _type(o) == "PipeConnector"]


@_operation("create_pipe", changes=True)
def create_pipe(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a pipe or duct along a path, with a fitting at each bend."""
    import Arch

    level = _level(doc, args.get("level"))
    points = _path(doc, args.get("path"), level)
    kind = args.get("kind", "pipe")
    if kind not in ("pipe", "duct"):
        raise BimError("kind must be pipe or duct")
    rectangular = args.get("width") is not None or args.get("height") is not None
    if rectangular and args.get("diameter") is not None:
        raise BimError("Pass diameter, or width and height, not both")
    if rectangular:
        if args.get("width") is None or args.get("height") is None:
            raise BimError("A rectangular duct needs width and height")
        width = _positive(args["width"], "width")
        height = _positive(args["height"], "height")
        size = max(width, height)
    else:
        default = 200 if kind == "duct" else 50
        size = _positive(args.get("diameter") or default, "diameter")
    wall = _length(args.get("wall_thickness", 0), "wall_thickness", minimum=0)
    if wall * 2 >= (min(width, height) if rectangular else size):
        raise BimError("wall_thickness leaves no space inside")
    # Each bend takes a piece of the straight parts on both sides of it.
    taken = [0.0] * len(points)
    for i in range(1, len(points) - 1):
        a, b = points[i - 1] - points[i], points[i + 1] - points[i]
        angle = a.getAngle(b)
        if angle < math.radians(20):
            raise BimError(f"The bend at path[{i}] is too sharp")
        if angle < math.pi - 1e-3:
            taken[i] = size * math.tan((math.pi - angle) / 2)
    for i in range(len(points) - 1):
        length = points[i].distanceToPoint(points[i + 1])
        if length < taken[i] + taken[i + 1] + 1:
            raise BimError(
                f"The part from path[{i}] to path[{i + 1}] is {length:.0f} mm, but its "
                f"bends need {taken[i] + taken[i + 1]:.0f} mm; move the points apart"
            )
    word = "Duct" if kind == "duct" else "Pipe"
    name = _count_label(doc, f"Ifc{word}Segment", word, args)
    pipes, fittings = [], []
    for i in range(len(points) - 1):
        label = name if len(points) == 2 else f"{name}.{i + 1}"
        pipe = Arch.makePipe(_line(points[i : i + 2], f"{label} axis"))
        pipe.Label = label
        if rectangular:
            pipe.ProfileType = "Rectangle"
            pipe.Width, pipe.Height = width, height
        else:
            pipe.Diameter = size
        pipe.WallThickness = wall
        _set_enum(pipe, "IfcType", f"{word} Segment")
        _predefined(pipe)
        _assign(pipe, level)
        pipes.append(pipe)
    doc.recompute()
    for i in range(1, len(points) - 1):
        if not taken[i]:
            continue  # straight on
        fitting = Arch.makePipeConnector([pipes[i - 1], pipes[i]], radius=size)
        fitting.Label = f"{name} bend {i}"
        _set_enum(fitting, "IfcType", f"{word} Fitting")
        _predefined(fitting)
        _assign(fitting, level)
        fittings.append(fitting)
    doc.recompute()
    return {
        "pipes": [_describe(p) for p in pipes],
        "fittings": [f.Name for f in fittings],
    }


@_operation("create_equipment", changes=True)
def create_equipment(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a box that stands for a device, with its real size and IFC class."""
    import Arch
    import Part

    level = _level(doc, args.get("level"))
    point = _point(doc, args.get("point"), "point")
    size = args.get("size")
    if not isinstance(size, (list, tuple)) or len(size) != 3:
        raise BimError("size must be [width, depth, height]")
    x, y, z = (_positive(v, f"size[{i}]") for i, v in enumerate(size))
    ifc_class = str(args.get("ifc_class") or "")
    word = re.sub(r"(?<!^)(?=[A-Z])", " ", ifc_class.removeprefix("Ifc"))
    label = _count_label(doc, ifc_class, word, args)
    base = doc.addObject("Part::Feature", "EquipmentShape")
    base.Label = f"{label} shape"
    base.Shape = Part.makeBox(x, y, z, V(-x / 2, -y / 2, 0))
    _hide(base)
    item = Arch.makeEquipment(base)
    item.Label = label
    item.Placement = FreeCAD.Placement(
        V(
            point.x,
            point.y,
            _elevation(level) + _length(args.get("base", 0), "base"),
        ),
        FreeCAD.Rotation(V(0, 0, 1), _angle(args.get("rotation", 0), "rotation")),
    )
    set_ifc_class(doc, {"ids": [item.Name], "ifc_class": ifc_class})
    _add_property(item, "App::PropertyString", "McpKind", "equipment")
    _assign(item, level)
    doc.recompute()
    return {"equipment": _describe(item)}


# ---------------------------------------------------------------------------
# Furniture and appliances from the FreeCAD parts library
# ---------------------------------------------------------------------------

_LIBRARY_SUFFIXES = (".step", ".stp", ".fcstd")  # best first
_LIBRARY_LIMIT = 30_000_000  # bytes; a larger file blocks FreeCAD for long
_HOME_FOLDERS = ("Architectural Parts", "Industrial Design", "HVAC")
_SHAPES: dict[tuple[str, int], Any] = {}

# First match in the name of an item: IFC class and predefined type.
_ITEM_CLASSES = (
    (r"fridge|refrigerat|freezer", "IfcElectricAppliance", "FRIDGE_FREEZER"),
    (r"dishwasher", "IfcElectricAppliance", "DISHWASHER"),
    (r"laundry ?machine|washing.?machine", "IfcElectricAppliance", "WASHINGMACHINE"),
    (r"dryer", "IfcElectricAppliance", "TUMBLEDRYER"),
    (r"microwave", "IfcElectricAppliance", "MICROWAVE"),
    (r"stove|oven|cook", "IfcElectricAppliance", "ELECTRICCOOKER"),
    (r"kitchen.?hood", "IfcElectricAppliance", None),
    (r"\btv\b|television", "IfcAudioVisualAppliance", "DISPLAY"),
    (r"nightstand|cabinet|closet|sideboard", "IfcFurniture", None),
    (r"toilet", "IfcSanitaryTerminal", "TOILETPAN"),
    (r"bidet", "IfcSanitaryTerminal", "BIDET"),
    (r"wash ?basin", "IfcSanitaryTerminal", "WASHHANDBASIN"),
    (r"shower", "IfcSanitaryTerminal", "SHOWER"),
    (r"bath ?tub", "IfcSanitaryTerminal", "BATH"),
    (r"\bsink", "IfcSanitaryTerminal", "SINK"),
    (r"faucet", "IfcValve", "FAUCET"),
    (r"lamp|\blight", "IfcLightFixture", None),
    (r"radiator", "IfcSpaceHeater", "RADIATOR"),
    (r"boiler", "IfcBoiler", None),
    (r"sofa|couch|armchair", "IfcFurniture", "SOFA"),
    (r"chair|stool", "IfcFurniture", "CHAIR"),
    (r"desk", "IfcFurniture", "DESK"),
    (r"table", "IfcFurniture", "TABLE"),
    (r"\bbed", "IfcFurniture", "BED"),
    (r"shel(f|ves)", "IfcFurniture", "SHELF"),
)


def _library() -> Path:
    """Folder of the FreeCAD parts library."""
    chosen = FreeCAD.ParamGet("User parameter:Plugins/parts_library").GetString(
        "destination", ""
    )
    folders = [Path(chosen)] if chosen else []
    folders.append(Path(FreeCAD.getUserAppDataDir()) / "Mod" / "parts_library")
    for folder in folders:
        if folder.is_dir():
            return folder.resolve()
    raise BimError(
        "The FreeCAD parts library is not installed. In FreeCAD choose Tools > "
        "Addon manager, install parts_library (about 1.5 GB) and restart FreeCAD. "
        "Until then use bim_create_equipment for a box with the right size"
    )


def _library_items(root: Path) -> dict[str, Path]:
    """Items by their path without suffix, each with its best file."""
    items: dict[str, Path] = {}
    for folder, folders, files in os.walk(root):
        folders[:] = sorted(f for f in folders if not f.startswith("."))
        for name in sorted(files):
            path = Path(folder) / name
            suffix = path.suffix.lower()
            if suffix not in _LIBRARY_SUFFIXES:
                continue
            key = path.relative_to(root).with_suffix("").as_posix()
            best = items.get(key)
            if best is None or _LIBRARY_SUFFIXES.index(
                suffix
            ) < _LIBRARY_SUFFIXES.index(best.suffix.lower()):
                items[key] = path
    return items


def _item_words(key: str) -> str:
    return re.sub(r"[_\-]+", " ", key.rsplit("/", 1)[-1]).lower()


def _item_class(key: str) -> tuple[str, str | None]:
    for pattern, ifc_class, predefined in _ITEM_CLASSES:
        if re.search(pattern, _item_words(key)):
            return ifc_class, predefined
    return "IfcFurniture", None


@_operation("find_furniture", changes=False)
def find_furniture(_doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Search the parts library by name and folder."""
    items = _library_items(_library())
    words = str(args.get("query") or "").lower().split()
    home = [k for k in items if k.startswith(_HOME_FOLDERS)]
    if not words:
        folders: dict[str, int] = {}
        for key in home:
            folder = key.rpartition("/")[0]
            folders[folder] = folders.get(folder, 0) + 1
        return {"folders": folders, "items_in_library": len(items)}

    def rank(key: str) -> tuple[bool, bool, str]:
        named = all(w in _item_words(key) for w in words)
        return not key.startswith(_HOME_FOLDERS), not named, key

    found = sorted((k for k in items if all(w in k.lower() for w in words)), key=rank)
    limit = 40
    result: dict[str, Any] = {
        "items": [{"item": k, "ifc_class": _item_class(k)[0]} for k in found[:limit]]
    }
    if len(found) > limit:
        result["not_shown"] = len(found) - limit
    if not found:
        result["hint"] = (
            "Nothing matches all words. Try one other word, or no query for the folders"
        )
    return result


def _library_item(value: Any) -> tuple[str, Path]:
    """Find one item by its path in the library or by its unique name."""
    root = _library()
    items = _library_items(root)
    wanted = str(value or "").replace("\\", "/").strip("/")
    if Path(wanted).suffix.lower() in _LIBRARY_SUFFIXES:
        wanted = wanted.rsplit(".", 1)[0]
    matches = [k for k in items if k.lower() == wanted.lower()] or [
        k for k in items if k.rsplit("/", 1)[-1].lower() == wanted.lower()
    ]
    if len(matches) != 1:
        close = matches or [
            k for k in items if wanted and _item_words(wanted) in _item_words(k)
        ]
        hint = f"; did you mean {', '.join(sorted(close)[:5])}" if close else ""
        raise BimError(
            f"The library has {'several items' if matches else 'no item'} "
            f"{value!r}{hint}. Use an item from bim_find_furniture"
        )
    path = items[matches[0]]
    if not path.resolve().is_relative_to(root):
        raise BimError(f"{matches[0]} is outside the library")
    return matches[0], path


def _read_document(path: Path) -> list[Any]:
    """Shapes of a FreeCAD file, which is opened hidden and closed again."""
    import Part

    def opened() -> Any:
        documents: list[Any] = list(FreeCAD.listDocuments().values())
        return next(
            (
                d
                for d in documents
                if d.FileName and Path(d.FileName).resolve() == path.resolve()
            ),
            None,
        )

    active = FreeCAD.ActiveDocument
    source = opened()
    keep = source is not None  # the user has the file open: only look at it
    try:
        source = source or FreeCAD.openDocument(str(path), True)
        return [Part.getShape(o) for o in source.RootObjects if o.Visibility]
    finally:
        if not keep:
            source = source or opened()
            if source is not None:
                FreeCAD.closeDocument(source.Name)
        if active is not None:
            FreeCAD.setActiveDocument(active.Name)


def _item_shape(key: str, path: Path) -> Any:
    """Shape of an item with its lowest point and its middle at the origin."""
    import Part

    info = path.stat()
    if info.st_size > _LIBRARY_LIMIT:
        raise BimError(f"{key} is too large ({info.st_size / 1e6:.0f} MB)")
    known = (str(path), info.st_mtime_ns)
    if known not in _SHAPES:
        if path.suffix.lower() == ".fcstd":
            shapes = _read_document(path)
        else:
            shapes = [Part.read(str(path))]
        parts: list[Any] = []
        for shape in shapes:
            if not shape.isNull():
                parts += shape.Solids or shape.Shells or shape.Faces
        if not parts:
            raise BimError(f"{key} contains no solid shape; choose another item")
        shape = Part.makeCompound([p.copy() for p in parts])
        box = shape.BoundBox
        if not 1 < box.DiagonalLength < 50_000:
            raise BimError(f"{key} has no usable size; choose another item")
        shape.translate(V(-box.Center.x, -box.Center.y, -box.ZMin))
        while len(_SHAPES) > 20:
            _SHAPES.pop(next(iter(_SHAPES)))
        _SHAPES[known] = shape
    return _SHAPES[known].copy()


def _room_side(space: Any, side: Any) -> tuple[Any, Any, Any]:
    """Longest edge of a room on one side, from west or south, and its normal."""
    outward = _side(side)
    points = _wire_points(_space_face(space).OuterWire)
    edges = []
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        normal = V(b.y - a.y, a.x - b.x, 0) / a.distanceToPoint(b)
        if normal.dot(outward) > 0.7072:
            edges.append((a.distanceToPoint(b), a, b, normal))
    if not edges:
        raise BimError(f"Room {space.Label!r} has no wall on its {side} side")
    _, a, b, normal = max(edges, key=lambda e: e[0])
    along = b - a
    if (along.x if abs(along.x) > abs(along.y) else along.y) < 0:
        a, b = b, a
    return a, b, normal


def _item_warnings(item: Any, level: Any, room: Any) -> list[str]:
    """What stands in the way of a placed item."""
    import Part

    box, warnings = item.Shape.BoundBox, []
    plan = Part.makePlane(box.XLength, box.YLength, V(box.XMin, box.YMin, 0))
    others = [o for o in level.Group if _kind(o) and o != item]
    if room is not None and plan.cut(_space_face(room)).Area > 1000:
        warnings.append(f"The item does not fit inside room {room.Name} ({room.Label})")
    for other in others:
        kind = _kind(other)
        if kind in ("equipment", "stairs", "structure", "wall"):
            shape = other.Shape
            if shape.isNull() or not box.intersect(shape.BoundBox):
                continue
            body = Part.makeBox(
                box.XLength, box.YLength, box.ZLength, V(box.XMin, box.YMin, box.ZMin)
            )
            overlap = body.common(shape).BoundBox if shape.Solids else None
            if (
                overlap is not None
                and min(overlap.XLength, overlap.YLength, overlap.ZLength) > 5
            ):
                warnings.append(f"The item overlaps {other.Name} ({other.Label})")
    for wall in (o for o in others if _type(o) == "Wall"):
        axis = _axis(wall)
        if axis is None:
            continue
        for door in _openings_of(wall):
            info = _opening_info(door, axis)
            if info["sill"] > 100:
                continue
            free = 600
            corners = [
                axis.start + axis.dir * along + axis.normal * across
                for along, across in (
                    (info["offset"], axis.low - free),
                    (info["offset"] + info["width"], axis.low - free),
                    (info["offset"] + info["width"], axis.high + free),
                    (info["offset"], axis.high + free),
                )
            ]
            if _face(corners, 0).common(plan).Area > 1000:
                warnings.append(
                    f"The item stands less than {free} mm from {door.Name} "
                    f"({door.Label})"
                )
    return warnings


@_operation("place_furniture", changes=True)
def place_furniture(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Place an item of the parts library in the model."""
    import Arch

    room = _find(doc, args["room"]) if args.get("room") else None
    if room is not None and _type(room) != "Space":
        raise BimError(f"{room.Name} is not a room")
    if room is not None and not args.get("level"):
        level = _level_of(room)
    else:
        level = _level(doc, args.get("level"))
    if (args.get("point") is None) == (args.get("side") is None):
        raise BimError("Pass point, or room and side")
    if args.get("side") is not None and room is None:
        raise BimError("side needs a room")
    if args.get("position", "middle") != "middle" and room is None:
        raise BimError("position needs a room and a side")
    key, path = _library_item(args.get("item"))
    shape = _item_shape(key, path)
    rotation = _angle(args.get("rotation", 0), "rotation")
    up = V(0, 0, 1)
    if args.get("point") is not None:
        point = _point(doc, args["point"], "point")
        turn = FreeCAD.Rotation(up, rotation)
    else:
        first, last, outward = _room_side(room, args["side"])
        # Items of the library have their back on the +Y side.
        facing = math.degrees(math.atan2(outward.y, outward.x)) - 90
        turn = FreeCAD.Rotation(up, facing + rotation)
        frame = shape.copy()
        frame.Placement = FreeCAD.Placement(V(), FreeCAD.Rotation(up, rotation))
        width, depth = frame.BoundBox.XLength, frame.BoundBox.YLength
        along = last - first
        length = along.Length
        near = args.get("position", "middle")
        near = (length - width) / 2 if near == "middle" else _length(near, "position")
        if near < -TOL or near + width > length + TOL:
            raise BimError(
                f"The item is {width:.0f} mm wide and does not fit there; the "
                f"{args['side']} side of the room is {length:.0f} mm long"
            )
        gap = _length(args.get("gap", 0), "gap", minimum=0)
        point = (
            first + along / length * (near + width / 2) - outward * (gap + depth / 2)
        )
    ifc_class, predefined = _item_class(key)
    if args.get("ifc_class"):
        ifc_class, predefined = str(args["ifc_class"]), None
    word = re.sub(r"[_\-]+", " ", key.rsplit("/", 1)[-1])
    label = args.get("name") or word
    base = doc.addObject("Part::Feature", "EquipmentShape")
    base.Label = f"{label} shape"
    base.Shape = shape
    _hide(base)
    item = Arch.makeEquipment(base)
    item.Label = label
    z = _elevation(level) + _length(args.get("base", 0), "base")
    item.Placement = FreeCAD.Placement(V(point.x, point.y, z), turn)
    set_ifc_class(doc, {"ids": [item.Name], "ifc_class": ifc_class})
    if predefined:
        _predefined(item, predefined)
    _add_property(item, "App::PropertyString", "McpKind", "equipment")
    _add_property(item, "App::PropertyString", "McpItem", key)
    _assign(item, level)
    doc.recompute()
    box = shape.BoundBox
    return {
        "furniture": _describe(item),
        "size": [_r(box.XLength), _r(box.YLength), _r(box.ZLength)],
        "warnings": _item_warnings(item, level, room),
    }


@_operation("create_curtain_wall", changes=True)
def create_curtain_wall(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a glass wall with vertical and horizontal mullions."""
    import Arch

    level = _level(doc, args.get("level"))
    start = _point(doc, args.get("start"), "start")
    end = _point(doc, args.get("end"), "end")
    length = start.distanceToPoint(end)
    if length < 100:
        raise BimError("A curtain wall must be at least 100 mm long")
    height = _positive(args.get("height") or _level_height(level), "height")
    up = V(0, 0, _elevation(level) + _length(args.get("base", 0), "base"))
    mullion = _positive(args.get("mullion", 50), "mullion")
    panel_width = _positive(args.get("panel_width", 1200), "panel_width")
    panel_height = _positive(args.get("panel_height") or height, "panel_height")
    if min(panel_width, panel_height) <= mullion:
        raise BimError("The panels must be larger than the mullions")
    label = _count_label(doc, "IfcCurtainWall", "Curtain wall", args)
    wall = Arch.makeCurtainWall(_line([start + up, end + up], f"{label} axis"))
    wall.Label = label
    wall.Height = height
    wall.VerticalSections = max(1, math.ceil(length / panel_width - 1e-6))
    wall.HorizontalSections = max(1, math.ceil(height / panel_height - 1e-6))
    for name in ("Vertical", "Horizontal"):
        setattr(wall, f"{name}MullionWidth", mullion)
        setattr(wall, f"{name}MullionHeight", mullion)
    _set_enum(wall, "IfcType", "Curtain Wall")
    _predefined(wall)
    _assign(wall, level)
    doc.recompute()
    return {
        "curtain_wall": {
            **_describe(wall),
            "columns": int(wall.VerticalSections),
            "rows": int(wall.HorizontalSections),
        }
    }


@_operation("create_panel", changes=True)
def create_panel(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a thin plate, flat in plan or standing on a line."""
    import Arch

    level = _level(doc, args.get("level"))
    z = _elevation(level) + _length(args.get("base", 0), "base")
    thickness = _positive(args.get("thickness", 18), "thickness")
    standing = args.get("start") is not None or args.get("end") is not None
    if standing == (args.get("outline") is not None):
        raise BimError(
            "Pass outline for a flat panel, or start, end and height for a standing one"
        )
    if standing:
        start = _point(doc, args.get("start"), "start")
        end = _point(doc, args.get("end"), "end")
        if start.distanceToPoint(end) < 1:
            raise BimError("start and end are the same point")
        height = _positive(args.get("height") or _level_height(level), "height")
        low, high = V(0, 0, z), V(0, 0, z + height)
        import Part

        corners = [start + low, end + low, end + high, start + high]
        face = Part.Face(Part.makePolygon([*corners, corners[0]]))
    else:
        face = _face(_outline(doc, args["outline"]), z)
    label = _count_label(doc, "IfcPlate", "Panel", args)
    base = doc.addObject("Part::Feature", "PanelOutline")
    base.Label = f"{label} outline"
    base.Shape = face
    _hide(base)
    panel = Arch.makePanel(base, thickness=thickness)
    panel.Label = label
    _set_enum(panel, "IfcType", "Plate")
    _predefined(panel)
    _assign(panel, level)
    doc.recompute()
    return {"panel": _describe(panel)}


@_operation("create_truss", changes=True)
def create_truss(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a truss with two chords and diagonal rods between two points."""
    import Arch

    level = _level(doc, args.get("level"))
    start = _point(doc, args.get("start"), "start")
    end = _point(doc, args.get("end"), "end")
    if start.distanceToPoint(end) < 100:
        raise BimError("A truss must be at least 100 mm long")
    height = _positive(args.get("height", 500), "height")
    last = _positive(args.get("end_height") or height, "end_height")
    member = _positive(args.get("member", 60), "member")
    if min(height, last) <= 2 * member:
        raise BimError("The truss must be higher than its two chords")
    base = args.get("base")
    z = _elevation(level) + (
        _level_height(level) if base is None else _length(base, "base")
    )
    sections = int(
        args.get("sections") or max(2, round(start.distanceToPoint(end) / 1000))
    )
    if not 1 <= sections <= 100:
        raise BimError("sections must be 1 to 100")
    label = _count_label(doc, "IfcElementAssembly", "Truss", args)
    up = V(0, 0, z)
    truss = Arch.makeTruss(_line([start + up, end + up], f"{label} axis"))
    truss.Label = label
    truss.HeightStart, truss.HeightEnd = height, last
    truss.StrutWidth = truss.StrutHeight = member
    truss.RodSize = member / 2
    truss.RodSections = sections
    _set_enum(truss, "IfcType", "Element Assembly")
    _predefined(truss, "TRUSS")
    _assign(truss, level)
    doc.recompute()
    return {"truss": _describe(truss)}


@_operation("create_frame", changes=True)
def create_frame(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a member that follows a path, such as a steel portal or an edge trim."""
    import Arch

    level = _level(doc, args.get("level"))
    points = _path(doc, args.get("path"), level)
    label = _count_label(doc, "IfcMember", "Frame", args)
    if args.get("profile"):
        profile = _profile(doc, args["profile"])
    else:
        width = _positive(args.get("width", 100), "width")
        height = _positive(args.get("height", width), "height")
        size = f"{width:g}x{height:g}"
        profile = Arch.makeProfile([0, "REC", f"REC{size}", "R", width, height])
        profile.Label = f"{size} profile"
        _hide(profile)
    path = _line(points, f"{label} path", closed=bool(args.get("closed")))
    doc.recompute()
    frame = Arch.makeFrame(path, profile)
    frame.Label = label
    _set_enum(frame, "IfcType", "Member")
    _predefined(frame)
    _assign(frame, level)
    doc.recompute()
    return {"frame": {**_describe(frame), "profile": profile.Label.split()[0]}}


def _rebars(host: Any) -> list[Any]:
    """Reinforcement made with these tools for one element."""
    return [
        o
        for o in host.InList
        if "McpRebar" in o.PropertiesList and getattr(o, "Host", None) == host
    ]


def _rebar_lines(host: Any, spec: dict[str, Any], size: float) -> tuple[Any, ...]:
    """Path of the first bar, direction of the row and the distance it covers."""
    kind = getattr(host, "McpKind", "")
    local = host.Shape.copy()
    local.Placement = host.Placement.inverse().multiply(local.Placement)
    box = local.BoundBox
    x, y, z = V(1, 0, 0), V(0, 1, 0), V(0, 0, 1)
    along, across, depth = {
        "beam": (x, y, z),
        "column": (z, x, y),
        "slab": (y, x, z) if spec["direction"] == "y" else (x, y, z),
    }[kind]
    low, high = V(box.XMin, box.YMin, box.ZMin), V(box.XMax, box.YMax, box.ZMax)

    def edges(axis: Any, margin: float) -> tuple[float, float]:
        a, b = low.dot(axis) + margin, high.dot(axis) - margin
        if b - a < 1:
            raise BimError(f"{host.Name} is too small for this cover and diameter")
        return a, b

    def at(a: float, b: float, c: float) -> Any:
        return host.Placement.multVec(along * a + across * b + depth * c)

    cover = spec["cover"]
    if spec["kind"] == "stirrups":
        first, last = edges(along, cover + size / 2)
        left, right = edges(across, cover + size / 2)
        bottom, top = edges(depth, cover + size / 2)
        path = [
            at(first, left, bottom),
            at(first, right, bottom),
            at(first, right, top),
            at(first, left, top),
        ]
        return path, True, host.Placement.Rotation.multVec(along), last - first
    # Main bars lie inside the stirrups, which are assumed to be 10 mm.
    inside = cover + size / 2 + (0 if kind == "slab" else 10)
    first, last = edges(along, cover)
    left, right = edges(across, inside)
    levels = edges(depth, inside)
    c = levels[1] if spec["face"] == "top" else levels[0]
    path = [at(first, left, c), at(last, left, c)]
    return path, False, host.Placement.Rotation.multVec(across), right - left


def _fit_rebars(host: Any) -> None:
    """Put the reinforcement back in place after its element changed."""
    rebars = _rebars(host)
    for rebar in rebars:
        spec, size = json.loads(rebar.McpRebar), float(rebar.Diameter)
        path, _closed, direction, distance = _rebar_lines(host, spec, size)
        # FreeCAD may already have moved the bars along with their host.
        rebar.Placement = rebar.Base.Placement = FreeCAD.Placement()
        rebar.Base.Points = path
        rebar.Direction = direction
        rebar.Distance = distance
        if spec["spacing"]:
            rebar.Amount = math.ceil(distance / spec["spacing"] - 1e-6) + 1
    if rebars:
        host.Document.recompute()


@_operation("create_rebar", changes=True)
def create_rebar(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Reinforce a rectangular beam, column or slab with bars or stirrups."""
    import Arch

    host = _find(doc, args.get("host"))
    host_kind: Any = getattr(host, "McpKind", "")
    if host_kind not in ("beam", "column", "slab") or bool(
        getattr(host, "McpProfile", None)
    ):
        raise BimError(
            "host must be a rectangular beam, a rectangular column or a slab"
        )
    if host_kind == "slab":
        data = json.loads(host.McpOutline)
        size = host.Shape.BoundBox
        solid = size.XLength * size.YLength * size.ZLength
        if data["holes"] or abs(host.Shape.Volume - solid) > solid * 1e-6:
            raise BimError(
                "Only rectangular slabs without holes, parallel to the axes, can be "
                "reinforced"
            )
    kind = args.get("kind", "bars")
    if kind not in ("bars", "stirrups"):
        raise BimError("kind must be bars or stirrups")
    if kind == "stirrups" and host_kind == "slab":
        raise BimError("A slab has no stirrups")
    amount, spacing = args.get("amount"), args.get("spacing")
    if (amount is None) == (spacing is None):
        raise BimError("Pass amount or spacing")
    if amount is not None and not 2 <= int(amount) <= 500:
        raise BimError("amount must be 2 to 500")
    spec = {
        "kind": kind,
        "face": args.get("face", "bottom") if kind == "bars" else None,
        "direction": args.get("direction", "x") if host_kind == "slab" else None,
        "cover": _length(args.get("cover", 30), "cover", minimum=0),
        "spacing": _positive(spacing, "spacing") if spacing is not None else None,
    }
    if spec["face"] not in (None, "bottom", "top"):
        raise BimError("face must be bottom or top")
    if spec["direction"] not in (None, "x", "y"):
        raise BimError("direction must be x or y")
    diameter = _positive(args.get("diameter", 12), "diameter")
    path, closed, direction, distance = _rebar_lines(host, spec, diameter)
    count = int(amount) if amount else math.ceil(distance / spec["spacing"] - 1e-6) + 1
    if count > 500:
        raise BimError(f"This spacing gives {count} bars; 500 is the limit")
    label = _count_label(doc, "IfcReinforcingBar", "Rebar", args)
    line = _line(path, f"{label} path", closed=closed)
    doc.recompute()
    rebar = Arch.makeRebar(host, line, diameter=diameter, amount=count, offset=0)
    rebar.Label = label
    rebar.OffsetStart = rebar.OffsetEnd = 0
    rebar.Direction, rebar.Distance = direction, distance
    _predefined(rebar, "LIGATURE" if kind == "stirrups" else "MAIN")
    if kind == "stirrups":
        rebar.Rounding = 2
    _add_property(rebar, "App::PropertyString", "McpRebar", json.dumps(spec))
    level = _level_of(host)
    if level:
        _assign(rebar, level)
    doc.recompute()
    return {
        "rebar": {**_describe(rebar), "bar_spacing": _r(distance / (count - 1))},
        "total_length_m": _r(float(rebar.TotalLength) / 1000, 2),
    }


# ---------------------------------------------------------------------------
# Stairs
# ---------------------------------------------------------------------------


def _railings(stairs: Any) -> list[Any]:
    names = ("RailingLeft", "RailingRight")
    return [r for r in (getattr(stairs, n, None) for n in names) if r is not None]


def _remove_railings(doc: Any, stairs: Any) -> None:
    for railing in _railings(stairs):
        base = getattr(railing, "Base", None)
        doc.removeObject(railing.Name)
        if base is not None and not base.InList:
            doc.removeObject(base.Name)


@_operation("create_stairs", changes=True)
def create_stairs(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a straight flight; the start is the left corner when going up."""
    import Arch

    level = _level(doc, args.get("level"))
    start = _point(doc, args.get("start"), "start")
    height = _positive(args.get("height") or _level_height(level), "height")
    steps = int(args.get("steps") or math.ceil(height / 180))
    if steps < 2:
        raise BimError("Stairs need at least 2 steps")
    length = _positive(args.get("length", (steps - 1) * 280), "length")
    label = _count_label(doc, "IfcStair", "Stairs", args)
    before = {o.Name for o in doc.Objects}
    stairs = Arch.makeStairs(
        length=length,
        width=_positive(args.get("width", 1000), "width"),
        height=height,
        steps=steps,
    )
    stairs.Label = label
    stairs.Placement = FreeCAD.Placement(
        V(start.x, start.y, _elevation(level)),
        FreeCAD.Rotation(V(0, 0, 1), _angle(args.get("direction", 0), "direction")),
    )
    _predefined(stairs, "STRAIGHT_RUN_STAIR", "STRAIGHT_RUN")
    _assign(stairs, level)
    # FreeCAD adds a railing on both sides.
    railings = [
        o for o in doc.Objects if o.Name not in before and o.Name != stairs.Name
    ]
    for i, railing in enumerate(o for o in railings if hasattr(o, "IfcType")):
        railing.Label = f"{label} railing {i + 1}"
        if args.get("railings", True):
            _set_enum(railing, "IfcType", "Railing")
            _assign(railing, level)
    if not args.get("railings", True):
        _remove_railings(doc, stairs)
    doc.recompute()
    warnings = []
    riser, tread = float(stairs.RiserHeight), float(stairs.TreadDepth)
    if not 590 <= 2 * riser + tread <= 660:
        warnings.append(
            f"Uncomfortable stairs: 2 x riser {riser:.0f} + tread {tread:.0f} is "
            f"{2 * riser + tread:.0f} mm; 590 to 660 mm is usual"
        )
    return {"stairs": _describe(stairs), "warnings": warnings}


# ---------------------------------------------------------------------------
# Rooms
# ---------------------------------------------------------------------------


def _regions(level: Any) -> list[Any]:
    """Closed plan areas between the walls of a level, as faces at Z 0."""
    faces = _wall_faces(level)
    if not faces:
        return []
    walls = _union(faces)
    box = walls.BoundBox
    margin = 1000
    frame = _face(
        [
            V(box.XMin - margin, box.YMin - margin, 0),
            V(box.XMax + margin, box.YMin - margin, 0),
            V(box.XMax + margin, box.YMax + margin, 0),
            V(box.XMin - margin, box.YMax + margin, 0),
        ],
        0,
    )
    return [
        f for f in frame.cut(walls).Faces if f.BoundBox.XMin > box.XMin - margin / 2
    ]


def _region_at(regions: list[Any], point: Any) -> Any:
    return next(
        (f for f in regions if f.isInside(V(point.x, point.y, 0), 0.01, True)), None
    )


def _space_face(space: Any) -> Any:
    """Plan face of a room at Z 0."""
    shape = space.Base.Shape if space.Base else space.Shape
    bottom = min(shape.Faces, key=lambda f: f.CenterOfMass.z)
    face = bottom.copy()
    if space.Base:
        face.transformShape(space.Placement.toMatrix())
    face.translate(V(0, 0, -face.BoundBox.ZMin))
    return face


def _set_space_shape(space: Any, face: Any, z: float, height: float) -> None:
    prism = face.copy()
    prism.translate(V(0, 0, z))
    prism = prism.extrude(V(0, 0, height))
    prism.transformShape(space.Placement.inverse().toMatrix())
    space.Base.Shape = prism


@_operation("create_space", changes=True)
def create_space(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a room from a point between walls or from an outline."""
    import Arch

    level = _level(doc, args.get("level"))
    height = _positive(args.get("height") or _level_height(level), "height")
    if (args.get("point") is None) == (args.get("outline") is None):
        raise BimError("Pass either point (inside closed walls) or outline")
    seed = None
    if args.get("point") is not None:
        seed = _point(doc, args["point"])
        face = _region_at(_regions(level), seed)
        if face is None:
            raise BimError(
                f"[{seed.x:.0f}, {seed.y:.0f}] is not inside an area closed by walls "
                f"on level {level.Label!r}"
            )
    else:
        face = _face(_outline(doc, args["outline"]), 0)
    label = _count_label(doc, "IfcSpace", "Room", args)
    base = doc.addObject("Part::Feature", "RoomShape")
    base.Label = f"{label} shape"
    base.Shape = face.extrude(V(0, 0, height))
    space = Arch.makeSpace(base)
    space.Label = label
    _set_space_shape(space, face, _elevation(level), height)
    _hide(base)
    _add_property(space, "App::PropertyBool", "McpFollowsWalls", seed is not None)
    _add_property(space, "App::PropertyVector", "McpSeed", seed or V(0, 0, 0))
    _add_property(space, "App::PropertyLength", "McpHeight", height)
    _add_property(
        space, "App::PropertyString", "McpNumber", str(args.get("number") or "")
    )
    _add_property(space, "App::PropertyArea", "McpTargetArea", 0)
    _set_room_data(space, args)
    _predefined(space, "INTERNAL", "SPACE")
    _assign(space, level)
    doc.recompute()
    return {"space": _describe(space)}


def _set_room_data(space: Any, args: dict[str, Any]) -> None:
    if args.get("name"):
        space.Label = str(args["name"])
        if "LongName" in space.PropertiesList:
            space.LongName = str(args["name"])
    if "number" in args:
        space.McpNumber = str(args["number"] or "")
    if "target_area" in args:
        # Areas are in square metres; FreeCAD stores mm2.
        space.McpTargetArea = _number(args["target_area"], "target_area", "m^2") * 1e6
    if args.get("use"):
        options = space.getEnumerationsOfProperty("SpaceType") or []
        match = next(
            (o for o in options if o.lower() == str(args["use"]).lower()), None
        )
        if match is None:
            space.Description = str(args["use"])
        else:
            space.SpaceType = match


@_operation("update_space", changes=True)
def update_space(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Change a room's data, or move its walls with bim_update_room."""
    space = _find(doc, args.get("id"))
    if _type(space) != "Space" or "McpSeed" not in space.PropertiesList:
        raise BimError(f"{space.Name} is not a room made with these tools")
    _set_room_data(space, args)
    if "height" in args:
        space.McpHeight = _positive(args["height"], "height")
        level = _level_of(space)
        _set_space_shape(
            space, _space_face(space), _elevation(level), float(space.McpHeight)
        )
    doc.recompute()
    return {"space": _describe(space)}


def _refresh_spaces(doc: Any) -> list[str]:
    """Rebuild rooms that follow walls. Returns warnings."""
    warnings, changed = [], False
    for level in _levels(doc):
        spaces = [
            o
            for o in level.Group
            if _type(o) == "Space" and getattr(o, "McpFollowsWalls", False)
        ]
        if not spaces:
            continue
        regions = _regions(level)
        used: dict[int, Any] = {}
        for space in spaces:
            old = _space_face(space)
            face = _region_at(regions, space.McpSeed)
            if face is None:  # the point is now in a wall: use the old middle
                face = _region_at(regions, old.CenterOfMass)
            if face is None:
                warnings.append(
                    f"Room {space.Name} ({space.Label}) is no longer closed by walls "
                    "and kept its old shape"
                )
                continue
            index = regions.index(face)
            if index in used:
                warnings.append(
                    f"Rooms {used[index].Name} and {space.Name} are now one area"
                )
            used[index] = space
            height, z = float(space.McpHeight), _elevation(level)
            if (
                abs(face.Area - old.Area) > 1
                or face.CenterOfMass.distanceToPoint(old.CenterOfMass) > 0.01
                or abs(space.Shape.BoundBox.ZMin - z) > 0.01
            ):
                _set_space_shape(space, face, z, height)
                box = face.BoundBox
                middle = V(box.Center.x, box.Center.y, 0)
                if face.isInside(middle, 0.01, False):
                    space.McpSeed = middle
                changed = True
    if changed:
        doc.recompute()
    return warnings


def _door_rooms(opening: Any, spaces: list[Any]) -> list[Any]:
    """Rooms on both sides of an opening."""
    axis = _axis(opening.Hosts[0]) if opening.Hosts else None
    if axis is None:
        return []
    info = _opening_info(opening, axis)
    middle = axis.start + axis.dir * (info["offset"] + info["width"] / 2)
    result = []
    for across in (axis.low - 50, axis.high + 50):
        point = middle + axis.normal * across
        for space in spaces:
            if _space_face(space).isInside(point, 0.01, True):
                result.append(space)
    return result


def _stairs_at(doc: Any, level: Any) -> list[tuple[Any, Any]]:
    """Stairs that start or end on a level, each with its rectangle in plan."""
    levels = sorted(_levels(doc), key=lambda item: item.Placement.Base.z)
    below = levels[: levels.index(level)][-1:] if level in levels else []
    result = []
    for owner in [*below, level]:
        for item in owner.Group:
            if _type(item) == "Stairs" and not item.Shape.isNull():
                box = item.Shape.BoundBox
                low, high = V(box.XMin, box.YMin, 0), V(box.XMax, box.YMax, 0)
                corners = [low, V(high.x, low.y, 0), high, V(low.x, high.y, 0)]
                result.append((item, _face(corners, 0)))
    return result


@_operation("check_layout", changes=False)
def check_layout(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Check rooms for overlaps, missing doors and areas below target."""
    levels = [_level(doc, args["level"])] if args.get("level") else _levels(doc)
    rooms, problems = [], []
    for level in levels:
        spaces = [o for o in level.Group if _type(o) == "Space"]
        faces = {s.Name: _space_face(s) for s in spaces}
        doors: dict[str, list[str]] = {s.Name: [] for s in spaces}
        links: dict[str, set[str]] = {s.Name: set() for s in spaces}
        for wall in level.Group:
            for opening in _openings_of(wall) if _type(wall) == "Wall" else []:
                if _ifc(opening) == "IfcWindow":
                    continue
                sides = _door_rooms(opening, spaces)
                for space in sides:
                    doors[space.Name].append(opening.Name)
                    links[space.Name] |= {
                        o.Name for o in sides if o.Name != space.Name
                    } or {"outside"}
        for stairs, reached in _stairs_at(doc, level):
            for space in spaces:
                if faces[space.Name].common(reached).Area > reached.Area / 2:
                    links[space.Name].add(stairs.Name)
        for i, space in enumerate(spaces):
            area = faces[space.Name].Area / 1e6
            target = float(getattr(space, "McpTargetArea", 0) or 0) / 1e6
            rooms.append(
                {
                    "id": space.Name,
                    "name": space.Label,
                    "level": level.Name,
                    "area_m2": _r(area, 2),
                    "target_m2": _r(target, 2) if target else None,
                    "doors": doors[space.Name],
                    "connects_to": sorted(links[space.Name]),
                }
            )
            if not links[space.Name]:
                problems.append(f"{space.Label} ({space.Name}) has no door")
            if target and area < target - 0.005:
                problems.append(
                    f"{space.Label} ({space.Name}) has {area:.2f} m2, "
                    f"target {target:.2f} m2"
                )
            for other in spaces[i + 1 :]:
                shared = faces[space.Name].common(faces[other.Name]).Area
                if shared > 100:
                    problems.append(
                        f"{space.Label} and {other.Label} overlap by {shared / 1e6:.2f} m2"
                    )
        used = list(faces.values())
        for region in _regions(level):
            if not any(f.common(region).Area > 100 for f in used):
                c = region.CenterOfMass
                problems.append(
                    f"The area around [{c.x:.0f}, {c.y:.0f}] on {level.Label} "
                    f"({region.Area / 1e6:.2f} m2) is not a room yet"
                )
    return {"ok": not problems, "problems": problems, "rooms": rooms}


@_operation("get_areas", changes=False)
def get_areas(doc: Any, _args: dict[str, Any]) -> dict[str, Any]:
    """Net room areas and gross floor area per level."""
    result, total_net, total_gross = [], 0.0, 0.0
    for level in _levels(doc):
        rooms = [
            {
                "id": o.Name,
                "name": o.Label,
                "number": getattr(o, "McpNumber", "") or None,
                "area_m2": _r(_space_face(o).Area / 1e6, 2),
            }
            for o in level.Group
            if _type(o) == "Space"
        ]
        net = sum(_space_face(o).Area for o in level.Group if _type(o) == "Space") / 1e6
        gross = _signed_area(_walls_outline(level)) / 1e6 if _wall_faces(level) else 0.0
        total_net += net
        total_gross += gross
        result.append(
            {
                "level": level.Name,
                "name": level.Label,
                "net_m2": _r(net, 2),
                "gross_m2": _r(gross, 2),
                "rooms": rooms,
            }
        )
    return {
        "levels": result,
        "net_m2": _r(total_net, 2),
        "gross_m2": _r(total_gross, 2),
        "note": "Net areas exclude walls. Gross area is inside the outer wall faces.",
    }


# ---------------------------------------------------------------------------
# Layouts and grid
# ---------------------------------------------------------------------------


@_operation("create_grid", changes=True)
def create_grid(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create structural axes: numbers along X, letters along Y."""
    import Arch

    def positions(key: str) -> list[float]:
        values = args.get(key) or []
        if not values:
            raise BimError(f"{key} needs at least one spacing")
        total, result = 0.0, [0.0]
        for i, value in enumerate(values):
            total += _positive(value, f"{key}[{i}]")
            result.append(total)
        return result

    if _grids(doc):
        raise BimError("The document already has a grid; delete it first")
    xs, ys = positions("x_spacings"), positions("y_spacings")
    origin = _point(doc, args.get("origin", [0, 0]), "origin")
    extra = 1000.0
    axes = []
    for values, length, numbering, placement, name in (
        (
            xs,
            ys[-1],
            "1,2,3",
            FreeCAD.Placement(origin + V(0, -extra, 0), FreeCAD.Rotation()),
            "Grid X",
        ),
        (
            ys,
            xs[-1],
            "A,B,C",
            FreeCAD.Placement(
                origin + V(xs[-1] + extra, 0, 0), FreeCAD.Rotation(V(0, 0, 1), 90)
            ),
            "Grid Y",
        ),
    ):
        axis = Arch.makeAxis(len(values), 1000, name=name)
        axis.Label = name
        axis.Distances = [values[0]] + [b - a for a, b in itertools.pairwise(values)]
        axis.Length = length + 2 * extra
        axis.Placement = placement
        if FreeCAD.GuiUp and axis.ViewObject:
            with suppress(Exception):
                axis.ViewObject.NumberingStyle = numbering
        axes.append(axis)
    grid = Arch.makeAxisSystem(axes, name=str(args.get("name") or "Grid"))
    grid.Label = str(args.get("name") or "Grid")
    _add_property(grid, "App::PropertyFloatList", "McpGridX", xs)
    _add_property(grid, "App::PropertyFloatList", "McpGridY", ys)
    _add_property(grid, "App::PropertyVector", "McpGridOrigin", origin)
    doc.recompute()
    return {
        "id": grid.Name,
        "points": {k: _xy(p) for k, p in list(_grid_points(grid).items())[:MAX_LIST]},
    }


def _layout_segments(rooms: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Unique wall lines of a layout; a line used by one room only is outer."""
    corners: list[Any] = []
    for points in rooms.values():
        for p in points:
            if not any(p.distanceToPoint(c) < TOL for c in corners):
                corners.append(p)
    pieces: list[dict[str, Any]] = []
    for points in rooms.values():
        for i, a in enumerate(points):
            b = points[(i + 1) % len(points)]
            line = b - a
            length = line.Length
            unit = line / length
            cuts = [0.0, length]
            for c in corners:
                along = (c - a).dot(unit)
                if TOL < along < length - TOL and (c - a - unit * along).Length < TOL:
                    cuts.append(along)
            cuts.sort()
            for s, e in itertools.pairwise(cuts):
                p, q = a + unit * s, a + unit * e
                match = next(
                    (
                        x
                        for x in pieces
                        if (
                            x["a"].distanceToPoint(q) < TOL
                            and x["b"].distanceToPoint(p) < TOL
                        )
                        or (
                            x["a"].distanceToPoint(p) < TOL
                            and x["b"].distanceToPoint(q) < TOL
                        )
                    ),
                    None,
                )
                if match:
                    match["outer"] = False
                else:
                    pieces.append({"a": p, "b": q, "outer": True})
    # Join pieces that continue in a straight line and have the same function.
    merged = True
    while merged:
        merged = False
        for i, x in enumerate(pieces):
            for y in pieces[i + 1 :]:
                if x["outer"] != y["outer"]:
                    continue
                d1, d2 = x["b"] - x["a"], y["b"] - y["a"]
                if abs(d1.dot(d2)) < 0.99999 * d1.Length * d2.Length:
                    continue
                shared = next(
                    (
                        (p, q)
                        for p, q in (("a", "a"), ("a", "b"), ("b", "a"), ("b", "b"))
                        if x[p].distanceToPoint(y[q]) < TOL
                    ),
                    None,
                )
                if shared is None:
                    continue
                p, q = shared
                far = y["b" if q == "a" else "a"]
                if p == "b":
                    x["b"] = far
                else:
                    x["a"] = far
                pieces.remove(y)
                merged = True
                break
            if merged:
                break
    return pieces


@_operation("create_layout", changes=True)
def create_layout(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create a floor plan from rooms: shared walls once, rooms, doors, windows."""
    level = _level(doc, args.get("level"))
    specs = args.get("rooms") or []
    if not specs:
        raise BimError("rooms needs at least one room")
    outer = _positive(args.get("outer_thickness", 300), "outer_thickness")
    inner = _positive(args.get("inner_thickness", 120), "inner_thickness")
    height = _positive(args.get("height") or _level_height(level), "height")
    rooms: dict[str, list[Any]] = {}
    for i, item in enumerate(specs):
        name = str(item.get("name") or f"Room {i + 1}")
        if name in rooms:
            raise BimError(f"Two rooms are called {name!r}")
        if item.get("outline"):
            rooms[name] = _outline(doc, item["outline"], f"rooms[{i}].outline")
        elif item.get("origin") is not None and item.get("size"):
            corner = _point(doc, item["origin"], f"rooms[{i}].origin")
            x, y = (_positive(s, f"rooms[{i}].size") for s in item["size"])
            rooms[name] = [
                corner,
                corner + V(x, 0, 0),
                corner + V(x, y, 0),
                corner + V(0, y, 0),
            ]
        else:
            raise BimError(f"rooms[{i}] needs outline, or origin and size")
    names = list(rooms)
    faces = {n: _face(p, 0) for n, p in rooms.items()}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = faces[a].common(faces[b]).Area
            if shared > 100:
                raise BimError(f"{a!r} and {b!r} overlap by {shared / 1e6:.2f} m2")
    walls = []
    for piece in _layout_segments(rooms):
        is_outer = piece["outer"]
        wall = _new_wall(
            doc,
            level,
            piece["a"],
            piece["b"],
            thickness=outer if is_outer else inner,
            height=height,
            align="Center",
            name=None,
        )
        wall.IfcProperties = {
            **wall.IfcProperties,
            "IsExternal": f"Pset_WallCommon;;IfcBoolean;;{is_outer}",
        }
        walls.append(wall)
    axes = _level_axes(level)
    for i, axis in enumerate(axes):
        for other in axes[i + 1 :]:
            _refuse_duplicate(axis, other)
    _join_level(level)
    doc.recompute()
    spaces = {}
    for item, name in zip(specs, names, strict=True):
        point = _inside_point(faces[name])
        spaces[name] = create_space(
            doc,
            {
                **{k: item[k] for k in ("number", "use", "target_area") if k in item},
                "name": name,
                "level": level.Name,
                "point": [point.x, point.y],
                "height": height,
            },
        )["space"]
    openings = []
    for i, item in enumerate(args.get("doors") or []):
        openings.append(
            _layout_opening(doc, level, "door", item, spaces, f"doors[{i}]")
        )
    for i, item in enumerate(args.get("windows") or []):
        openings.append(
            _layout_opening(doc, level, "window", item, spaces, f"windows[{i}]")
        )
    return {
        "walls": [_describe(w) for w in walls],
        "rooms": [_describe(doc.getObject(s["id"])) for s in spaces.values()],
        "openings": openings,
        "note": "Room sizes were taken as wall centre lines; net areas are smaller.",
    }


def _inside_point(face: Any) -> Any:
    """A point well inside a face, also for L-shaped faces."""
    middle = face.CenterOfMass
    if face.isInside(middle, 1, False):
        return middle
    box, best, distance = face.BoundBox, None, -1.0
    import Part

    for i in range(1, 16):
        for j in range(1, 16):
            p = V(box.XMin + box.XLength * i / 16, box.YMin + box.YLength * j / 16, 0)
            if face.isInside(p, 1, False):
                gap = face.OuterWire.distToShape(Part.Vertex(p))[0]
                if gap > distance:
                    best, distance = p, gap
    if best is None:
        raise BimError("A room is too narrow")
    return best


def _room_walls(space: Any, level: Any) -> list[tuple[_Axis, float, float, Any]]:
    """Walls around a room: axis, contact from/to along it, outward normal."""
    result = []
    points = _wire_points(_space_face(space).OuterWire)
    axes = _level_axes(level)
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        edge = b - a
        outward = V(edge.y, -edge.x, 0) / edge.Length
        probe = outward * 5
        for axis in axes:
            if abs(axis.dir.dot(edge)) < 0.999 * edge.Length:
                continue
            across = axis.across((a + b) / 2 + probe)
            if not axis.low - TOL <= across <= axis.high + TOL:
                continue
            s, e = sorted((axis.along(a), axis.along(b)))
            t0, t1 = (axis.along(p) for p in _trimmed(axis))
            s, e = max(s, t0), min(e, t1)
            if e - s > TOL:
                result.append((axis, s, e, outward))
    return result


def _layout_opening(
    doc: Any,
    level: Any,
    kind: str,
    item: dict[str, Any],
    spaces: dict[str, Any],
    what: str,
) -> dict[str, Any]:
    """Place a door or window by room names and sides."""
    wanted = item.get("between") or [item.get("room"), "outside"]
    if len(wanted) != 2 or wanted[0] not in spaces:
        raise BimError(f"{what} needs a known room, or two rooms in between")
    first = doc.getObject(spaces[wanted[0]]["id"])
    candidates = _room_walls(first, level)
    if item.get("side"):
        outward = _side(item["side"])
        candidates = [c for c in candidates if c[3].dot(outward) > 0.7]
    options = []
    others = [
        (n, _room_walls(doc.getObject(s["id"]), level)) for n, s in spaces.items()
    ]
    for axis, start, end, _ in candidates:
        shared = [
            (n, max(start, s), min(end, e))
            for n, walls in others
            if n != wanted[0]
            for other, s, e, _ in walls
            if other.wall == axis.wall and min(end, e) - max(start, s) > TOL
        ]
        if wanted[1] == "outside":
            if not shared:
                options.append((axis, start, end))
        else:
            options += [(axis, s, e) for n, s, e in shared if n == wanted[1]]
    if not options:
        raise BimError(f"{what}: no wall between {wanted[0]!r} and {wanted[1]!r}")
    axis, start, end = max(options, key=lambda o: o[2] - o[1])
    width = _length(item.get("width", _DEFAULT_SIZES[kind][0]), f"{what}.width")
    if width > end - start + TOL:
        raise BimError(f"{what}: only {end - start:.0f} mm of wall is available")
    position = item.get("position", "middle")
    if position == "middle":
        offset = (start + end - width) / 2
    else:
        # Callers know the plan, not the direction in which a wall was drawn.
        near = _length(position, f"{what}.position")
        if near < 0 or near + width > end - start + TOL:
            corner = "south" if abs(axis.dir.y) > abs(axis.dir.x) else "west"
            raise BimError(
                f"{what}: position {near:.0f} plus width {width:.0f} does not fit; "
                f"{end - start:.0f} mm of wall is free, from its {corner} end"
            )
        x, y = round(axis.dir.x, 6), round(axis.dir.y, 6)
        backwards = y < 0 if abs(y) > abs(x) else x < 0
        offset = end - near - width if backwards else start + near
    extra: dict[str, Any] = {
        k: item[k] for k in ("height", "sill", "preset", "name") if k in item
    }
    try:
        extra |= {"kind": kind, "wall": axis.wall.Name}
        extra |= {"offset": offset, "width": width}
        return dict(add_opening(doc, extra)["opening"])
    except BimError as error:
        raise BimError(f"{what}: {error}") from error


@_operation("update_room", changes=True)
def update_room(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Move one side of a room; the neighbouring rooms change with it."""
    space = _find(doc, args.get("id"))
    if _type(space) != "Space":
        raise BimError(f"{space.Name} is not a room")
    outward = _side(args.get("side"))
    distance = _length(args.get("distance"), "distance")
    level = _level_of(space)
    walls = {
        axis.wall.Name: axis
        for axis, _s, _e, normal in _room_walls(space, level)
        if normal.dot(outward) > 0.999
    }
    if not walls:
        raise BimError(
            f"{space.Label!r} has no straight wall on its {args['side']} side"
        )
    _move_axes(
        doc,
        {
            n: (a.start + outward * distance, a.end + outward * distance)
            for n, a in walls.items()
        },
        connected=True,
        rigid=True,
    )
    warnings = _refresh_spaces(doc)
    return {
        "room": _describe(space),
        "moved_walls": sorted(walls),
        "warnings": warnings,
        "areas": get_areas(doc, {})["levels"],
    }


# ---------------------------------------------------------------------------
# Reading the model
# ---------------------------------------------------------------------------


def _describe_level(level: Any) -> dict[str, Any]:
    return {
        "id": level.Name,
        "name": level.Label,
        "elevation": _r(_elevation(level)),
        "height": _r(_level_height(level)),
        "elements": len([o for o in level.Group if _kind(o)]),
    }


def _section(obj: Any) -> dict[str, Any]:
    if getattr(obj, "McpProfile", ""):
        return {"profile": obj.McpProfile}
    return {"width": _r(obj.Length), "depth": _r(obj.Width)}


def _describe_pipe(pipe: Any) -> dict[str, Any]:
    ends = _pipe_ends(pipe)
    data: dict[str, Any] = {"length": _r(pipe.Length)}
    if ends:
        data |= {"start": _xyz(ends[0]), "end": _xyz(ends[1])}
    if pipe.ProfileType == "Rectangle":
        return data | {"width": _r(pipe.Width), "height": _r(pipe.Height)}
    return data | {"diameter": _r(pipe.Diameter)}


def _describe(obj: Any) -> dict[str, Any]:
    """Short description of an element, with its main dimensions in mm."""
    kind = _kind(obj)
    level = _level_of(obj)
    data: dict[str, Any] = {
        "id": obj.Name,
        "name": obj.Label,
        "kind": kind,
        "ifc_class": _ifc(obj),
        "level": level.Name if level else None,
    }
    if kind == "wall":
        axis = _axis(obj)
        data["thickness"] = _r(obj.Width)
        data["height"] = _r(obj.Height)
        roof = _roof_of(obj)
        if roof is not None and not obj.Shape.isNull():
            data["height"] = _r(obj.Shape.BoundBox.ZLength)  # at the highest point
            data["ends_at_roof"] = roof.Name
        if axis:
            data |= {
                "start": _xy(axis.start),
                "end": _xy(axis.end),
                "length": _r(axis.length),
                "align": obj.Align,
            }
        else:
            data["length"] = _r(obj.Length)
            data["note"] = "Not a single straight wall; edit it in FreeCAD"
        openings = [o.Name for o in _openings_of(obj)]
        if openings:
            data["openings"] = openings
    elif kind == "opening":
        data |= {"width": _r(obj.Width), "height": _r(obj.Height)}
        host = obj.Hosts[0] if getattr(obj, "Hosts", None) else None
        data["wall"] = host.Name if host else None
        axis = _axis(host) if host else None
        if axis:
            info = _opening_info(obj, axis)
            data |= {"offset": _r(info["offset"]), "sill": _r(info["sill"])}
    elif kind == "space":
        face = _space_face(obj)
        data |= {
            "area_m2": _r(face.Area / 1e6, 2),
            "outline": [_xy(p) for p in _wire_points(face.OuterWire)],
            "height": _r(obj.Shape.BoundBox.ZLength),
        }
        if getattr(obj, "McpNumber", ""):
            data["number"] = obj.McpNumber
    elif getattr(obj, "McpKind", "") in ("slab", "roof"):
        outline = json.loads(obj.McpOutline)
        shift = obj.Placement.Base
        data |= {
            "thickness": _r(obj.Height),
            "top": _r(outline["z"] + shift.z),
            "outline": [
                [_r(x + shift.x), _r(y + shift.y)] for x, y, _ in outline["outline"]
            ],
            "holes": len(outline["holes"]),
        }
    elif getattr(obj, "McpKind", "") == "column":
        data |= {
            "point": _xy(obj.Placement.Base),
            **_section(obj),
            "height": _r(obj.Height),
        }
    elif getattr(obj, "McpKind", "") == "beam":
        start, end = _beam_ends(obj)
        data |= {
            "start": _xy(start),
            "end": _xy(end),
            **(
                {"profile": obj.McpProfile}
                if getattr(obj, "McpProfile", "")
                else {"width": _r(obj.Width), "height": _r(obj.Height)}
            ),
            "top": _r(obj.Placement.Base.z + _beam_depth(obj) / 2),
        }
    elif kind == "pipe":
        data |= _describe_pipe(obj)
    elif kind == "rebar" and "McpRebar" in obj.PropertiesList:
        data |= {
            "host": obj.Host.Name if obj.Host else None,
            "diameter": _r(obj.Diameter),
            "amount": int(obj.Amount),
            **{k: v for k, v in json.loads(obj.McpRebar).items() if v is not None},
        }
    elif kind == "stairs":
        data |= {
            "width": _r(obj.Width),
            "height": _r(obj.Height),
            "steps": int(obj.NumberOfSteps),
            "riser": _r(obj.RiserHeight),
            "tread": _r(obj.TreadDepth),
        }
    elif hasattr(obj, "Shape") and not obj.Shape.isNull():
        if getattr(obj, "McpItem", ""):
            data["item"] = obj.McpItem
        box = obj.Shape.BoundBox
        data["box"] = [
            [_r(box.XMin), _r(box.YMin), _r(box.ZMin)],
            [_r(box.XMax), _r(box.YMax), _r(box.ZMax)],
        ]
    if any(s in ("Invalid", "Error") for s in obj.State):
        data["error"] = "FreeCAD reports this object as invalid"
    return data


def _psets(obj: Any) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    properties = getattr(obj, "IfcProperties", None)
    if not isinstance(properties, dict):
        return result
    for key, text in properties.items():
        name, _, pset = key.partition(";;")
        parts = str(text).split(";;")
        if len(parts) == 3:
            pset, kind, value = parts
        elif len(parts) == 2:
            kind, value = parts
        else:
            continue
        result.setdefault(pset or "Default property set", {})[name] = _typed(
            kind, value
        )
    return result


def _typed(kind: str, value: str) -> Any:
    if kind in ("IfcBoolean", "IfcLogical"):
        return value.strip(".").lower() in ("true", "t", "1")
    with suppress(ValueError):
        if kind == "IfcInteger":
            return int(value)
        if kind in _REAL_TYPES:
            return float(value)
    return value


def _material(obj: Any) -> Any:
    material = getattr(obj, "Material", None)
    if material is None:
        return None
    if _type(material) == "MultiMaterial":
        return {
            "id": material.Name,
            "name": material.Label,
            "layers": [
                {"name": n, "material": m.Label if m else None, "thickness": _r(t)}
                for n, m, t in zip(
                    material.Names,
                    material.Materials,
                    material.Thicknesses,
                    strict=False,
                )
            ],
        }
    return {"id": material.Name, "name": material.Label}


def _revision(obj: Any) -> str:
    """Changes whenever the element is edited, by these tools or by hand."""
    data = [_describe(obj), _psets(obj), _material(obj)]
    if hasattr(obj, "Placement"):
        data.append([round(v, 3) for v in obj.Placement.toMatrix().A])
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def _check_revision(obj: Any, expected: Any) -> None:
    if expected and expected != _revision(obj):
        raise BimError(
            f"{obj.Name} ({obj.Label}) changed since you read it. "
            "Read it again with bim_get_element before editing"
        )


@_operation("get_structure", changes=False)
def get_structure(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Tree of project, site, building and levels, with element counts."""
    details = bool(args.get("elements"))
    levels = _levels(doc)

    def node(obj: Any) -> dict[str, Any]:
        kind = _is_container(obj)
        data: dict[str, Any] = {"id": obj.Name, "name": obj.Label, "type": kind}
        if kind == "level":
            data |= _describe_level(obj)
            counts: dict[str, int] = {}
            for item in _elements(doc):
                if _level_of(item) == obj:
                    counts[_ifc(item) or "none"] = (
                        counts.get(_ifc(item) or "none", 0) + 1
                    )
            data["classes"] = counts
            if details:
                items = [o for o in _elements(doc) if _level_of(o) == obj]
                data["items"] = [
                    {"id": o.Name, "name": o.Label, "ifc_class": _ifc(o)}
                    for o in items[:MAX_LIST]
                ]
                if len(items) > MAX_LIST:
                    data["more"] = len(items) - MAX_LIST
        children = [node(o) for o in getattr(obj, "Group", []) if _is_container(o)]
        if children:
            data["children"] = children
        return data

    roots = [o for o in doc.Objects if _is_container(o) and _parent(o) is None]
    loose = [o for o in _elements(doc) if _level_of(o) is None]
    result: dict[str, Any] = {
        "document": doc.Name,
        "tree": [node(o) for o in roots],
        "levels": [_describe_level(o) for o in levels],
        "units": "mm",
    }
    if loose:
        result["not_on_a_level"] = [
            {"id": o.Name, "name": o.Label, "ifc_class": _ifc(o)} for o in loose[:50]
        ]
    if _grids(doc):
        result["grids"] = [g.Name for g in _grids(doc)]
    projects = _imported_projects(doc)
    if projects:
        result["imported_ifc"] = [_describe_import(p) for p in projects]
    return result


@_operation("get_element", changes=False)
def get_element(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """One element in full."""
    obj = _find(doc, args.get("id"), imported=True)
    if _is_imported(obj):
        return _imported_element(obj)
    if _is_container(obj) == "level":
        return _describe_level(obj)
    if not _kind(obj):
        raise BimError(f"{obj.Name} ({_type(obj)}) is not a building element")
    data = _describe(obj)
    data["revision"] = _revision(obj)
    data["predefined_type"] = getattr(obj, "PredefinedType", None) or None
    data["property_sets"] = _psets(obj)
    data["material"] = _material(obj)
    guid = (getattr(obj, "IfcData", None) or {}).get("IfcUID")
    data["global_id"] = guid or None
    if hasattr(obj, "Shape") and not obj.Shape.isNull():
        data["volume_m3"] = _r(obj.Shape.Volume / 1e9, 4)
    if _type(obj) == "Wall":
        data["openings"] = [_describe(o) for o in _openings_of(obj)]
        axis, level = _axis(obj), _level_of(obj)
        if axis and level:
            data["connected_walls"] = [
                o.wall.Name
                for o in _level_axes(level)
                if o.wall != obj and _touches(axis, o)
            ]
    return data


def _touches(a: _Axis, b: _Axis) -> bool:
    for x, y in ((a, b), (b, a)):
        for p in (x.start, x.end):
            if (
                y.low - TOL <= y.across(p) <= y.high + TOL
                and -TOL <= y.along(p) <= y.length + TOL
            ):
                return True
    return False


_COMPARE = {
    "=": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


@_operation("query", changes=False)
def query(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Filter elements by class, level, name, room side or value."""
    if args.get("imported"):
        candidates = [o for p in _imported_projects(doc) for o in _imported_products(p)]
        level = args.get("level")
        if level:
            level = _find(doc, level, imported=True)
            if getattr(level, "Class", "") != "IfcBuildingStorey":
                raise BimError(f"{args['level']!r} is not a level of an imported file")
        read, on_level = _describe_imported, _imported_level
        class_of: Callable[[Any], str | None] = _imported_class
    else:
        candidates = _elements(doc)
        level = _level(doc, args["level"]) if args.get("level") else None
        read, on_level, class_of = _describe, _level_of, _ifc
    wanted = args.get("ifc_class")
    if wanted and not str(wanted).lower().startswith("ifc"):
        wanted = f"Ifc{wanted}"
    text = str(args.get("name_contains") or "").lower()
    limit = min(max(int(args.get("limit", 50)), 1), MAX_LIST)
    offset = max(int(args.get("offset", 0)), 0)
    found = []
    for obj in candidates:
        if wanted and (class_of(obj) or "").lower() != str(wanted).lower():
            continue
        if level and on_level(obj) != level:
            continue
        if text and text not in obj.Label.lower():
            continue
        data = read(obj)
        if all(_matches(obj, data, c) for c in args.get("where") or []):
            found.append(data)
    page = found[offset : offset + limit]
    result: dict[str, Any] = {"total": len(found), "elements": page}
    if offset + limit < len(found):
        result["next_offset"] = offset + limit
    return result


def _matches(obj: Any, data: dict[str, Any], condition: Any) -> bool:
    if not isinstance(condition, dict) or "field" not in condition:
        raise BimError("Each where item needs field, op and value")
    operator = condition.get("op", "=")
    if operator not in _COMPARE:
        raise BimError(f"op must be one of: {' '.join(_COMPARE)}")
    field, expected = str(condition["field"]), condition.get("value")
    if "." in field:
        pset, _, name = field.partition(".")
        sets = _imported_psets(obj) if _is_imported(obj) else _psets(obj)
        actual = sets.get(pset, {}).get(name)
    else:
        actual = data.get(field)
    if actual is None:
        return False
    if isinstance(actual, (int, float)) and not isinstance(actual, bool):
        expected = _number(expected, field, "m^2" if field.endswith("_m2") else "mm")
    try:
        return bool(_COMPARE[operator](actual, expected))
    except TypeError:
        return False


@_operation("get_selection", changes=False)
def get_selection(doc: Any, _args: dict[str, Any]) -> dict[str, Any]:
    """Building elements selected in the FreeCAD window."""
    if not FreeCAD.GuiUp:
        raise BimError("Selection needs the FreeCAD window")
    import FreeCADGui

    result, other = [], []
    for item in FreeCADGui.Selection.getSelectionEx(doc.Name):
        obj = item.Object
        if _kind(obj):
            result.append({**_describe(obj), "picked": list(item.SubElementNames)})
        else:
            other.append({"id": obj.Name, "name": obj.Label, "type": _type(obj)})
    return {"elements": result, "other_objects": other}


@_operation("get_quantities", changes=False)
def get_quantities(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Counts, lengths, areas and volumes per level and class."""
    level = _level(doc, args["level"]) if args.get("level") else None
    rows: dict[tuple[str, str], dict[str, float]] = {}
    for obj in _elements(doc):
        where = _level_of(obj)
        if level and where != level:
            continue
        key = (where.Label if where else "none", _ifc(obj) or "none")
        row = rows.setdefault(key, {"count": 0, "volume_m3": 0.0})
        row["count"] += 1
        kind = _kind(obj)
        if kind != "opening" and hasattr(obj, "Shape") and not obj.Shape.isNull():
            row["volume_m3"] += obj.Shape.Volume / 1e9
        axis = _axis(obj) if kind == "wall" else None
        if axis:
            a, b = _trimmed(axis)
            holes = sum(float(o.Width) * float(o.Height) for o in _openings_of(obj))
            length = a.distanceToPoint(b)
            row["length_m"] = row.get("length_m", 0) + length / 1000
            side = length * float(obj.Height) - holes
            if _roof_of(obj) is not None:
                side = obj.Shape.Volume / float(obj.Width)
            row["net_side_area_m2"] = row.get("net_side_area_m2", 0) + side / 1e6
        elif kind == "opening":
            row["area_m2"] = (
                row.get("area_m2", 0) + float(obj.Width) * float(obj.Height) / 1e6
            )
        elif kind == "space":
            row["area_m2"] = row.get("area_m2", 0) + _space_face(obj).Area / 1e6
        elif getattr(obj, "McpKind", "") in ("slab", "roof"):
            row["area_m2"] = row.get("area_m2", 0) + obj.Base.Shape.Area / 1e6
    return {
        "rows": [
            {
                "level": lvl,
                "ifc_class": cls,
                **{k: _r(v, 3) if k != "count" else int(v) for k, v in row.items()},
            }
            for (lvl, cls), row in sorted(rows.items())
        ]
    }


# ---------------------------------------------------------------------------
# Bill of materials in a spreadsheet
# ---------------------------------------------------------------------------
#
# The sheet starts with the whole house, where prices are typed in, followed by
# one block for each level. Quantities of a level are values from the model;
# everything else is a formula. "McpBill" remembers which row is what. An update
# inserts and removes rows, so FreeCAD keeps the user's own cells and formulas.

_BILL_HEADER = (
    "Item",
    "Size",
    "Count",
    "Area m2",
    "Volume m3",
    "Length m",
    "Price per",
    "Unit price",
    "Cost",
    "Notes",
)
_BILL_SECTIONS = (
    "Walls, slabs and roofs",
    "Columns, beams, stairs and other parts",
    "Doors and windows",
    "Furniture and equipment",
)
_BILL_INDENT = {"section": 4, "sum": 4, "share": 4, "item": 8}  # shows the hierarchy
_BILL_LINEAR = ("Railing", "Pipe", "Duct", "Cable")  # sold by length
_BILL_UNITS = {"m2": "D", "m3": "E", "m": "F", "pc": "C"}
_BILL_QUANTITIES = ("count", "area_m2", "volume_m3", "length_m")


def _bill_layers(obj: Any) -> list[tuple[str, float]]:
    """Materials of an element with their thickness, from the outside in."""
    material, width = getattr(obj, "Material", None), float(getattr(obj, "Width", 0))
    if material is None:
        return [("No material", width)]
    if _type(material) != "MultiMaterial":
        return [(material.Label, width)]
    sizes = [float(t) for t in material.Thicknesses]
    open_layers = sum(1 for t in sizes if not t)
    rest = max(width - sum(sizes), 0) / open_layers if open_layers else 0
    return [
        (part.Label if part else "No material", size or rest)
        for part, size in zip(material.Materials, sizes, strict=False)
    ]


def _bill_items(
    obj: Any, slabs: list[Any]
) -> list[tuple[int, str, str, dict[str, float]]]:
    """Section, item, size and quantities of one element.

    A wall or column often runs up to the next level, through the edge of the slab
    there. That part is built as slab, so it counts only there.
    """
    kind, part = _kind(obj), getattr(obj, "McpKind", "")
    shape = getattr(obj, "Shape", None)
    empty = kind != "opening" and (shape is None or shape.isNull())
    if empty or kind == "space" or _ifc(obj) == "IfcOpeningElement":
        return []
    if kind == "opening":
        width, height = float(obj.Width), float(obj.Height)
        name = str(_ifc(obj) or "Opening").removeprefix("Ifc")
        area = width * height / 1e6
        return [
            (2, name, f"{width:.0f} x {height:.0f} mm", {"count": 1, "area_m2": area})
        ]
    if kind == "equipment":
        base: Any = getattr(obj, "Base", None)
        shape = (base if hasattr(base, "Shape") else obj).Shape.copy()
        shape.Placement = FreeCAD.Placement()  # the same size however it is turned
        box = shape.BoundBox
        name = re.sub(r"[\s_-]*\d+$", "", obj.Label) or obj.Label
        if getattr(obj, "McpItem", ""):
            name = re.sub(r"[_\-]+", " ", obj.McpItem.rsplit("/", 1)[-1])
        size = f"{box.XLength:.0f} x {box.YLength:.0f} x {box.ZLength:.0f} mm"
        return [(3, name, size, {"count": 1})]
    volume = sum(s.Volume for s in obj.Shape.Solids) or obj.Shape.Volume
    if kind == "wall" or part == "column":
        box = obj.Shape.BoundBox
        for slab in slabs:
            if box.intersect(slab.Shape.BoundBox):
                volume -= obj.Shape.common(slab.Shape).Volume
        volume = max(volume, 0.0)
    layers = _bill_layers(obj)
    if kind == "wall":
        side = volume / float(obj.Width)
        total = sum(t for _, t in layers) or 1.0
        return [
            (
                0,
                name,
                f"Wall {size:.0f} mm",
                {
                    "count": 1,
                    "area_m2": side / 1e6,
                    "volume_m3": volume * size / total / 1e9,
                },
            )
            for name, size in layers
        ]
    material = layers[0][0]
    if part in ("slab", "roof") or kind == "roof":
        thickness = float(obj.Thickness[0] if kind == "roof" else obj.Height)
        word = "Roof" if kind == "roof" or part == "roof" else "Slab"
        quantities = {
            "count": 1.0,
            "area_m2": volume / thickness / 1e6,
            "volume_m3": volume / 1e9,
        }
        return [(0, material, f"{word} {thickness:.0f} mm", quantities)]
    data = _describe(obj)
    word = str(_ifc(obj) or kind or "Part").removeprefix("Ifc")
    word = re.sub(r"(?<!^)(?=[A-Z])", " ", word).capitalize()
    if data.get("profile"):
        word += f" {data['profile']}"
    elif data.get("diameter"):
        word += f" {data['diameter']:.0f} mm"
    elif part in ("column", "beam") and data.get("width"):
        depth = data.get("depth", data.get("height"))
        word += f" {data['width']:.0f} x {depth:.0f} mm"
    quantities = {"count": 1.0, "volume_m3": volume / 1e9}
    length = float(obj.Length) if _type(obj) == "Pipe" else data.get("length")
    if part == "column":
        length = data["height"]
    elif part == "beam":
        length = math.dist(data["start"], data["end"])
    if length:
        quantities["length_m"] = float(length) / 1000
    return [(1, material, word, quantities)]


def _bill_blocks(doc: Any) -> list[dict[str, Any]]:
    """Quantities for each level: section, then item and size."""
    blocks: dict[str, dict[str, Any]] = {
        o.Name: {"id": o.Name, "name": o.Label, "items": {}} for o in _levels(doc)
    }
    elements = _elements(doc)
    slabs = [o for o in elements if getattr(o, "McpKind", "") == "slab"]
    for obj in elements:
        level = _level_of(obj)
        key = level.Name if level else "-"
        block = blocks.setdefault(key, {"id": "-", "name": "No level", "items": {}})
        for section, item, size, quantities in _bill_items(obj, slabs):
            row = block["items"].setdefault((section, item, size), {})
            for name, value in quantities.items():
                row[name] = row.get(name, 0) + value
    return [b for b in blocks.values() if b["items"]]


def _bill_rows(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows of the sheet in their order, without row numbers."""
    everything = sorted({key for block in blocks for key in block["items"]})
    rows: list[dict[str, Any]] = [
        {"key": "title", "kind": "title"},
        {"key": "help", "kind": "help"},
        {"key": "header", "kind": "header"},
    ]

    def add(block: str, title: str, items: list[Any], values: dict[Any, Any]) -> None:
        rows.append({"key": f"{block}|block", "kind": "block", "a": title})
        for number, name in enumerate(_BILL_SECTIONS):
            inside = [k for k in items if k[0] == number]
            if not inside:
                continue
            at: dict[str, Any] = {"block": block, "section": number}
            key = f"{block}|{number}"
            rows.append({"key": key, "kind": "section", "a": name, **at})
            for item in inside:
                rows.append(
                    {
                        "key": f"{key}|{item[1]}|{item[2]}",
                        "kind": "item",
                        "a": item[1],
                        "b": item[2],
                        "item": item,
                        "values": values.get(item, {}),
                        **at,
                    }
                )
            rows.append({"key": f"{key}|sum", "kind": "sum", "a": "Subtotal", **at})
        rows.append(
            {
                "key": f"{block}|total",
                "kind": "total",
                "a": f"Total {title}",
                "block": block,
            }
        )

    add("", "Whole house", everything, {})
    for block in blocks:
        rows.append(
            {
                "key": f"{block['id']}|share",
                "kind": "share",
                "a": f"of which {block['name']}",
                "block": block["id"],
            }
        )
    for block in blocks:
        rows.append({"key": f"{block['id']}|gap", "kind": "gap"})
        add(block["id"], block["name"], sorted(block["items"]), block["items"])
    return rows


def _bill_cell(sheet: Any, cell: str) -> str:
    return str(sheet.getContents(cell) or "")


def _bill_text(sheet: Any, cell: str) -> str:
    return _bill_cell(sheet, cell).removeprefix("'")


def _bill_place(sheet: Any, old: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """Insert and remove rows so that every row of the bill has its place.

    Rows that the user added stay behind the row they were added to. Sets
    ``row`` on each item of ``rows``.
    """
    used = sheet.getUsedCells()
    last = max((int(re.sub(r"\D", "", c)) for c in used), default=0)
    texts = [
        (_bill_text(sheet, f"A{i}"), _bill_text(sheet, f"B{i}"))
        for i in range(1, last + 1)
    ]
    known = [(a, b) for _, a, b in old.get("rows", [])]
    present: list[str] = [f"user {i}" for i in range(last)]
    matcher = difflib.SequenceMatcher(None, known, texts, autojunk=False)
    for start, at, size in matcher.get_matching_blocks():
        for i in range(size):
            present[at + i] = old["rows"][start + i][0]
    # Rows of the bill whose text was edited are still rows of the bill.
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            for i in range(i2 - i1):
                present[j1 + i] = old["rows"][i1 + i][0]
    wanted: list[str] = [row["key"] for row in rows]
    for i, key in enumerate(present):
        if not key.startswith("user "):
            continue
        before = next((k for k in reversed(present[:i]) if k in wanted), None)
        wanted.insert(wanted.index(before) + 1 if before else len(wanted), key)
    changes = difflib.SequenceMatcher(None, present, wanted, autojunk=False)
    for tag, i1, i2, j1, j2 in reversed(changes.get_opcodes()):
        if tag in ("replace", "delete"):
            sheet.removeRows(str(i1 + 1), i2 - i1)
        if tag in ("replace", "insert"):
            sheet.insertRows(str(i1 + 1), j2 - j1)
    for row in rows:
        row["row"] = wanted.index(row["key"]) + 1


def _bill_write(
    sheet: Any, rows: list[dict[str, Any]], prices: dict[str, Any], currency: str
) -> None:
    """Write texts, quantities, formulas and styles."""
    at = {row["key"]: row["row"] for row in rows}

    def text(cell: str, value: str) -> None:
        sheet.set(cell, f"'{value}")

    for row in rows:
        n, kind = row["row"], row["kind"]
        line = f"A{n}:J{n}"
        if kind == "title":
            text(f"A{n}", f"Bill of materials{f' ({currency})' if currency else ''}")
        elif kind == "help":
            text(f"A{n}", "Type prices in yellow cells")
            text(f"B{n}", "Price per: m2, m3, m or pc")
        elif kind == "header":
            for column, name in zip("ABCDEFGHIJ", _BILL_HEADER, strict=True):
                text(f"{column}{n}", name)
        elif kind != "gap":
            text(f"A{n}", " " * _BILL_INDENT.get(kind, 0) + row["a"])
            if row.get("b"):
                text(f"B{n}", row["b"])
        if kind in ("title", "header", "block", "sum", "total"):
            sheet.setStyle(line, "bold")
        if kind == "section":
            sheet.setStyle(line, "italic")
        if kind in ("header", "block"):
            sheet.setBackground(line, (0.85, 0.89, 0.94))
            sheet.setForeground(line, (0.0, 0.0, 0.0))  # readable in a dark theme
        if kind == "item":
            house = row["block"] == ""
            parts = [
                at[key]
                for key in (
                    f"{other['block']}|{row['section']}|{row['a']}|{row['b']}"
                    for other in rows
                    if other["kind"] == "total" and other["block"]
                )
                if key in at
            ]
            for column, name in zip("CDEF", _BILL_QUANTITIES, strict=True):
                if house:
                    if name in row["has"]:
                        cells = "; ".join(f"{column}{p}" for p in parts)
                        sheet.set(f"{column}{n}", f"=sum({cells})")
                    else:
                        sheet.clear(f"{column}{n}")
                elif name in row["values"]:
                    value = row["values"][name]
                    number = f"{value:.0f}" if name == "count" else f"{value:.3f}"
                    sheet.set(f"{column}{n}", number)
                else:
                    sheet.clear(f"{column}{n}")
            if house:
                unit, price, note = prices.get(row["key"], ("", "", ""))
                default = "pc" if row["section"] >= 2 else "m2"
                if row["section"] == 1:
                    default = "m" if row["b"].startswith(_BILL_LINEAR) else "m3"
                sheet.set(f"G{n}", unit or f"'{default}")
                if price:
                    sheet.set(f"H{n}", price)
                if note:
                    sheet.set(f"J{n}", note)
                sheet.setBackground(f"G{n}:H{n}", (1.0, 0.97, 0.75))
                sheet.setForeground(f"G{n}:H{n}", (0.0, 0.0, 0.0))
            else:
                source = at[f"|{row['section']}|{row['a']}|{row['b']}"]
                sheet.set(f"G{n}", f"=G{source}")
                # sum() reads an empty price as 0; a plain reference is an error.
                sheet.set(f"H{n}", f"=sum(H{source}:H{source})")
            amount = f"sum(C{n}:C{n})"
            for unit, column in _BILL_UNITS.items():
                if unit != "pc":
                    cell = f"sum({column}{n}:{column}{n})"
                    amount = f"(G{n} == <<{unit}>> ? {cell} : {amount})"
            sheet.set(f"I{n}", f"={amount} * sum(H{n}:H{n})")
        elif kind == "sum":
            first = at[f"{row['block']}|{row['section']}"] + 1
            for column in ("EI", "CEI", "CI", "CI")[row["section"]]:
                sheet.set(f"{column}{n}", f"=sum({column}{first}:{column}{n - 1})")
        elif kind == "total":
            sums = [
                other["row"]
                for other in rows
                if other["kind"] == "sum" and other["block"] == row["block"]
            ]
            sheet.set(f"I{n}", f"=sum({'; '.join(f'I{i}' for i in sums)})")
        elif kind == "share":
            sheet.set(f"I{n}", f"=I{at[row['block'] + '|total']}")
    widths = (290, 200, 60, 80, 90, 80, 80, 90, 100, 200)
    for column, width in zip("ABCDEFGHIJ", widths, strict=True):
        sheet.setColumnWidth(column, width)


def _bill_prices(
    asked: Any, rows: list[dict[str, Any]], prices: dict[str, Any]
) -> None:
    """Take over prices from the caller; a name can match several rows."""
    for i, entry in enumerate(asked or []):
        name = str(entry.get("item") or "").strip().lower()
        size = str(entry.get("size") or "").strip().lower()
        found = [
            row
            for row in rows
            if row["kind"] == "item"
            and row["block"] == ""
            and row["a"].lower() == name
            and (not size or row["b"].lower() == size)
        ]
        if not found:
            names = sorted(
                {r["a"] for r in rows if r["kind"] == "item" and r["block"] == ""}
            )
            raise BimError(
                f"prices[{i}]: the bill has no item {entry.get('item')!r}"
                f"{f' with size {size!r}' if size else ''}; it has {', '.join(names)}"
            )
        price = entry.get("price")
        if not isinstance(price, (int, float)) or not 0 <= price < 1e12:
            raise BimError(f"prices[{i}]: price must be a number, 0 or more")
        unit = entry.get("per")
        if unit is not None and unit not in _BILL_UNITS:
            raise BimError(f"prices[{i}]: per must be m2, m3, m or pc")
        for row in found:
            old = prices.get(row["key"], ("", "", ""))
            prices[row["key"]] = (
                f"'{unit}" if unit else old[0],
                f"{price:.10g}",
                old[2],
            )


@_operation("update_bill_of_materials", changes=True)
def update_bill_of_materials(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Create the bill of materials, or bring it up to date with the model."""
    blocks = _bill_blocks(doc)
    if not blocks:
        raise BimError("There are no building elements to list")
    sheet = next((o for o in doc.Objects if "McpBill" in o.PropertiesList), None)
    created = sheet is None
    if sheet is None:
        sheet = doc.addObject("Spreadsheet::Sheet", "BillOfMaterials")
        sheet.Label = "Bill of materials"
        _add_property(sheet, "App::PropertyString", "McpBill", "{}")
        sheet.setEditorMode("McpBill", 2)
    old = json.loads(sheet.McpBill or "{}")
    rows = _bill_rows(blocks)
    for row in rows:
        if row["kind"] == "item" and row["block"] == "":
            row["has"] = {
                name for block in blocks for name in block["items"].get(row["item"], {})
            }
    _bill_place(sheet, old, rows)
    prices = {k: tuple(v) for k, v in old.get("prices", {}).items()}
    before = {key for key, _, _ in old.get("rows", [])}
    for row in rows:
        if row["kind"] == "item" and row["block"] == "" and row["key"] in before:
            n = row["row"]
            prices[row["key"]] = tuple(_bill_cell(sheet, f"{c}{n}") for c in "GHJ")
    _bill_prices(args.get("prices"), rows, prices)
    currency = str(args.get("currency") or old.get("currency") or "")
    _bill_write(sheet, rows, prices, currency)
    sheet.McpBill = json.dumps(
        {
            "rows": [
                [
                    row["key"],
                    _bill_text(sheet, f"A{row['row']}"),
                    _bill_text(sheet, f"B{row['row']}"),
                ]
                for row in rows
            ],
            # Also of items that are gone: they may come back.
            "prices": prices,
            "currency": currency,
        }
    )
    doc.recompute()
    return {"created": created, **_bill_report(sheet, rows, currency)}


def _bill_report(
    sheet: Any, rows: list[dict[str, Any]], currency: str
) -> dict[str, Any]:
    """Read the calculated sheet back."""

    def value(cell: str) -> Any:
        try:
            content = sheet.get(cell)
        except Exception:
            return None  # empty
        return _r(content, 3) if isinstance(content, (int, float)) else content

    items, totals, missing = [], {}, 0
    for row in rows:
        n = row["row"]
        if row["kind"] == "total":
            totals[row["a"].removeprefix("Total ")] = value(f"I{n}")
        if row["kind"] != "item" or row["block"]:
            continue
        item = {"row": n, "item": row["a"], "size": row["b"]}
        for column, name in zip("CDEF", _BILL_QUANTITIES, strict=True):
            if name in row["has"]:
                item[name] = value(f"{column}{n}")
        price = value(f"H{n}")
        if price is None:
            missing += 1
        else:
            item |= {"per": value(f"G{n}"), "price": price, "cost": value(f"I{n}")}
        items.append(item)
    warnings = []
    bad = [
        c
        for c in sheet.getUsedCells()
        if str(value(c) or "").startswith("ERR") and _bill_cell(sheet, c)[:1] == "="
    ]
    if bad:
        warnings.append(f"Cells with an error in the sheet: {', '.join(bad[:20])}")
    if missing:
        warnings.append(f"{missing} of {len(items)} items have no price yet")
    if any(item["item"] == "No material" for item in items):
        warnings.append(
            "Some elements have no material; set it with bim_set_material and update"
        )
    return {
        "sheet": sheet.Name,
        "items": items[:MAX_LIST],
        "cost": totals,
        **({"currency": currency} if currency else {}),
        "warnings": warnings,
    }


_PLAN_COLOURS = {
    "pipe": "#5dade2",
    "fitting": "#5dade2",
    "equipment": "#d5dbdb",
    "curtain_wall": "#76d7c4",
}


@_operation("get_plan_view", changes=False)
def get_plan_view(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Draw a dimensioned plan of one level as a PNG image."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as error:
        raise BimError("The plan image needs matplotlib in FreeCAD") from error
    level = _level(doc, args.get("level"))
    labels = bool(args.get("ids", True))
    figure = Figure(figsize=(10, 8), dpi=int(min(max(args.get("dpi", 100), 50), 200)))
    canvas = FigureCanvasAgg(figure)
    ax = figure.add_axes((0.06, 0.06, 0.9, 0.88))
    style = {"ha": "center", "va": "center", "clip_on": True}

    def fill(points: list[Any], **kwargs: Any) -> None:
        ax.fill([p.x for p in points], [p.y for p in points], **kwargs)

    for obj in level.Group:
        if _type(obj) == "Space":
            face = _space_face(obj)
            fill(_wire_points(face.OuterWire), facecolor="#eaf3fb", edgecolor="none")
            p = _inside_point(face)
            size = face.OuterWire.BoundBox
            ax.text(
                p.x,
                p.y,
                f"{obj.Label}\n{face.Area / 1e6:.1f} m2"
                f"\n{size.XLength:.0f} x {size.YLength:.0f}",
                fontsize=9,
                color="#1b4f72",
                **style,
            )
        elif getattr(obj, "McpKind", "") == "column":
            box = obj.Shape.BoundBox
            fill(
                [
                    V(box.XMin, box.YMin),
                    V(box.XMax, box.YMin),
                    V(box.XMax, box.YMax),
                    V(box.XMin, box.YMax),
                ],
                facecolor="#7b241c",
                zorder=4,
            )
        elif _kind(obj) in _PLAN_COLOURS and not obj.Shape.isNull():
            box = obj.Shape.BoundBox
            fill(
                [
                    V(box.XMin, box.YMin),
                    V(box.XMax, box.YMin),
                    V(box.XMax, box.YMax),
                    V(box.XMin, box.YMax),
                ],
                facecolor=_PLAN_COLOURS[_kind(obj) or ""],
                edgecolor="#555555",
                linewidth=0.5,
                alpha=0.7,
                zorder=3,
            )
        elif _type(obj) == "Stairs":
            box = obj.Shape.BoundBox
            fill(
                [
                    V(box.XMin, box.YMin),
                    V(box.XMax, box.YMin),
                    V(box.XMax, box.YMax),
                    V(box.XMin, box.YMax),
                ],
                facecolor="#f5e6cc",
                edgecolor="#a0522d",
                hatch="//",
            )
    for face in _wall_faces(level):
        fill(_wire_points(face.OuterWire), facecolor="#444444", zorder=2)
    for axis in _level_axes(level):
        middle = (axis.start + axis.end) / 2
        turn = math.degrees(math.atan2(axis.dir.y, axis.dir.x))
        turn = turn - 180 if turn > 90 else turn + 180 if turn <= -90 else turn
        if labels:
            side = middle + axis.normal * (axis.high + 130)
            ax.text(
                side.x,
                side.y,
                f"{axis.wall.Name}  {axis.length:.0f}",
                fontsize=6,
                rotation=turn,
                color="#666666",
                zorder=5,
                **style,
            )
        for opening in _openings_of(axis.wall):
            info = _opening_info(opening, axis)
            a = axis.start + axis.dir * info["offset"]
            b = a + axis.dir * info["width"]
            low, high = axis.normal * axis.low, axis.normal * axis.high
            door = _ifc(opening) != "IfcWindow"
            fill(
                [a + low, b + low, b + high, a + high],
                facecolor="#ffffff" if door else "#8ecae6",
                edgecolor="#c0392b" if door else "#1b6ca8",
                zorder=3,
            )
            if labels:
                spot = (a + b) / 2 + axis.normal * (axis.low - 130)
                ax.text(
                    spot.x,
                    spot.y,
                    opening.Name,
                    fontsize=6,
                    rotation=turn,
                    color="#c0392b" if door else "#1b6ca8",
                    zorder=5,
                    **style,
                )
    for grid in _grids(doc):
        for key, p in _grid_points(grid).items():
            ax.plot([p.x], [p.y], "+", color="#999999")
            ax.annotate(key, (p.x, p.y), fontsize=6, color="#999999")
    ax.set_aspect("equal")
    ax.set_title(f"{level.Label} (elevation {_elevation(level):.0f} mm), north is up")
    ax.tick_params(labelsize=7)
    ax.margins(0.05)
    buffer = io.BytesIO()
    canvas.print_png(buffer)
    return {
        "level": level.Name,
        "format": "png",
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


# ---------------------------------------------------------------------------
# Move, copy, delete
# ---------------------------------------------------------------------------


def _translate(obj: Any, vector: Any) -> None:
    """Shift one element together with its base."""
    if _type(obj) == "PipeConnector" or "McpRebar" in obj.PropertiesList:
        return  # follows its pipes or its host
    if _type(obj) == "Wall":
        axis = _axis(obj)
        if axis is None:
            target = obj.Base if obj.Base else obj
            target.Placement.Base += vector
            return
        openings = [(o, _opening_info(o, axis)) for o in _openings_of(obj)]
        flat = V(vector.x, vector.y, 0)
        _set_axis(obj, axis.start + flat, axis.end + flat, axis.z + vector.z)
        new = _need_axis(obj)
        for opening, info in openings:
            _place_opening(opening, new, info["offset"], info["sill"])
        return
    if "McpSeed" in obj.PropertiesList:
        obj.McpSeed = obj.McpSeed + V(vector.x, vector.y, 0)
        shape = obj.Base.Shape.copy()
        shape.translate(obj.Placement.Rotation.inverted().multVec(vector))
        obj.Base.Shape = shape
        return
    if "McpOutline" in obj.PropertiesList:
        data = json.loads(obj.McpOutline)
        for ring in (data["outline"], *data["holes"]):
            for p in ring:
                p[0] += vector.x
                p[1] += vector.y
        data["z"] += vector.z
        obj.McpOutline = json.dumps(data)
        _slab_shape(obj)
        return
    base = getattr(obj, "Base", None)
    if getattr(obj, "McpProfile", ""):
        base = None
    target = base if base is not None and hasattr(base, "Placement") else obj
    target.Placement.Base += vector


@_operation("move", changes=True)
def move(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Move elements by a plan vector, without taking connected walls along."""
    vector = _point(doc, args.get("vector"), "vector")
    vector.z = _length(args.get("dz", 0), "dz")
    objects = [_find(doc, n) for n in args.get("ids") or []]
    if not objects:
        raise BimError("Pass the ids of the elements to move")
    levels = {}
    for obj in objects:
        if not _kind(obj):
            raise BimError(f"{obj.Name} is not a building element")
        if _type(obj) == "Window":
            if any(h in objects for h in obj.Hosts or []):
                continue  # moves with its wall
            axis = _need_axis(obj.Hosts[0]) if obj.Hosts else None
            if axis is None:
                raise BimError(f"{obj.Name} has no wall")
            if abs(vector.dot(axis.normal)) > TOL:
                raise BimError(f"{obj.Name} can only move along its wall")
            info = _opening_info(obj, axis)
            info["offset"] += vector.dot(axis.dir)
            info["sill"] += vector.z
            _check_opening(axis, info, ignore=obj)
            _place_opening(obj, axis, info["offset"], info["sill"])
            continue
        if getattr(obj, "McpFollowsWalls", False) and not any(
            _type(o) == "Wall" for o in objects
        ):
            raise BimError(f"Room {obj.Name} follows its walls; move the walls")
        _translate(obj, vector)
        level = _level_of(obj)
        if level:
            levels[level.Name] = level
    for level in levels.values():
        _join_level(level)
    doc.recompute()
    for obj in objects:
        _fit_rebars(obj)
    return {"moved": [_describe(o) for o in objects]}


def _with_helpers(objects: list[Any]) -> list[Any]:
    """Add bases and hosted openings to a list of elements."""
    result: list[Any] = []

    def add(obj: Any) -> None:
        if obj is not None and obj not in result:
            result.append(obj)

    for obj in objects:
        add(getattr(obj, "Base", None))
        add(obj)
        if _type(obj) == "Wall":
            for opening in _openings_of(obj):
                add(opening.Base)
                add(opening)
        for rebar in _rebars(obj):
            add(rebar.Base)
            add(rebar)
    for fitting in objects[0].Document.Objects:
        if _type(fitting) == "PipeConnector" and all(
            p in objects for p in fitting.Pipes
        ):
            add(fitting)
    return result


@_operation("copy", changes=True)
def copy(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Copy elements by a vector, or to another level."""
    objects = [_find(doc, n) for n in args.get("ids") or []]
    target = _level(doc, args["to_level"]) if args.get("to_level") else None
    if not objects and args.get("from_level"):
        source_level = _level(doc, args["from_level"])
        objects = [o for o in source_level.Group if _kind(o)]
    if not objects:
        raise BimError("Pass ids, or from_level")
    vector = _point(doc, args.get("vector", [0, 0]), "vector")
    if target is None and vector.Length < TOL:
        raise BimError("Pass vector or to_level")
    objects = [
        o
        for o in objects
        if not (_type(o) == "Window" and any(h in objects for h in o.Hosts or []))
        and not ("McpRebar" in o.PropertiesList and o.Host in objects)
        and _type(o) != "PipeConnector"
    ]
    if not objects:
        raise BimError("Copy the pipes; their fittings are copied with them")
    for obj in objects:
        if _type(obj) == "Window":
            raise BimError(f"Copy the wall of {obj.Name}, or add a new opening")
        if "McpRebar" in obj.PropertiesList:
            raise BimError(f"Copy the host of {obj.Name}, or create new rebar")
        if not _kind(obj):
            raise BimError(f"{obj.Name} is not a building element")
    sources = _with_helpers(objects)
    copies = doc.copyObject(sources, False)
    if not isinstance(copies, (list, tuple)):
        copies = [copies]
    pairs = dict(zip((o.Name for o in sources), copies, strict=True))
    doc.recompute()
    levels = {}
    result = []
    for source in sources:
        new = pairs[source.Name]
        new.Label = f"{source.Label} copy"
        if isinstance(getattr(new, "IfcData", None), dict):
            # A copy is a new building element and needs its own GlobalId.
            new.IfcData = {
                k: v
                for k, v in new.IfcData.items()
                if k not in ("IfcUID", "attributes")
            }
        if "GlobalId" in new.PropertiesList:
            new.GlobalId = ""
        if not _kind(new):
            _hide(new)
    for source in objects:
        new = pairs[source.Name]
        if _roof_of(new) not in (None, *copies):
            _release_wall(new)  # the roof of the original is not above the copy
        level = target or _level_of(source)
        old = _level_of(source)
        shift = V(vector.x, vector.y, 0)
        if level and old:
            shift.z = _elevation(level) - _elevation(old)
        if level:
            _assign(new, level)
            levels[level.Name] = level
            # What was as high as its storey gets the height of the new storey.
            for name in ("Height", "McpHeight"):
                if (
                    old
                    and name in new.PropertiesList
                    and abs(float(getattr(new, name)) - _level_height(old)) < TOL
                ):
                    setattr(new, name, _level_height(level))
        _translate(new, shift)
        result.append(new)
    done = {o.Name for o in objects}
    for source in sources:
        if source.Name in done or not _kind(source) or _type(source) == "Window":
            continue  # rebar and fittings come along with their element
        level = target or _level_of(source)
        if level:
            _assign(pairs[source.Name], level)
    for level in levels.values():
        axes = _level_axes(level)
        copied = {o.Name for o in result}
        for i, axis in enumerate(axes):
            for other in axes[i + 1 :]:
                if {axis.wall.Name, other.wall.Name} & copied:
                    _refuse_duplicate(axis, other)
        _join_level(level)
    doc.recompute()
    for new in result:
        _fit_rebars(new)
    return {
        "copies": [
            {"from": s.Name, **_describe(n)}
            for s, n in zip(objects, result, strict=True)
        ]
    }


@_operation("delete", changes=True)
def delete(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Delete elements with their openings and helper geometry."""
    objects = [_find(doc, n, imported=True) for n in args.get("ids") or []]
    if not objects:
        raise BimError("Pass the ids of the elements to delete")
    for obj in [o for o in objects if _is_imported(o)]:
        if obj.Class != "IfcProject":
            raise BimError(
                f"{obj.Name} ({obj.Label}) belongs to an imported IFC file; only the "
                "whole import can be deleted, by the id of its project"
            )
        objects.remove(obj)
        names = [o.Name for o in (obj, *obj.OutListRecursive) if _is_imported(o)]
        for name in names:
            if doc.getObject(name):
                doc.removeObject(name)
    if not objects:
        return {}
    # A caller that lists a roof together with its outline means the roof: the
    # outline goes with it below, so it is not a mistake.
    owned = {
        o.Name
        for o in objects
        if not _is_container(o)
        and not _kind(o)
        and o not in _grids(doc)
        and any(parent in objects for parent in o.InListRecursive)
    }
    objects = [o for o in objects if o.Name not in owned]
    levels = {}
    queue: list[Any] = []
    for obj in objects:
        if _is_container(obj):
            inside = [o for o in _elements(doc) if _level_of(o) == obj]
            nested = [o for o in getattr(obj, "Group", []) if _is_container(o)]
            if (inside or nested) and not args.get("with_contents"):
                raise BimError(
                    f"{obj.Name} ({obj.Label}) still contains {len(inside) or len(nested)} "
                    "items; set with_contents to delete them too"
                )
            if nested:
                raise BimError("Delete the levels first, then the building")
            queue += [o for o in inside if _type(o) != "Window"]
        elif not _kind(obj) and obj not in _grids(doc):
            owner = next((o for o in obj.InListRecursive if _kind(o)), None)
            hint = f"; it is part of {owner.Name}, delete that instead" if owner else ""
            raise BimError(f"{obj.Name} ({_type(obj)}) is not a building element{hint}")
        queue.append(obj)
        level = _level_of(obj)
        if level and level not in objects:
            levels[level.Name] = level
    names, bases = [], []
    for obj in list(queue):
        for part in [*_rebars(obj), *_fittings(obj)]:
            if part not in queue:
                queue.insert(0, part)
    for obj in queue:
        if _type(obj) == "Wall":
            for opening in _openings_of(obj):
                if opening.Name not in names:
                    names.append(opening.Name)
                    bases.append(opening.Base)
        if _type(obj) == "Window":
            for host in obj.Hosts or []:
                host.touch()
        if _type(obj) == "Stairs":
            for railing in _railings(obj):
                if railing.Name not in names:
                    names.append(railing.Name)
                    bases.append(getattr(railing, "Base", None))
        if obj in _grids(doc):
            bases += list(obj.Axes)
        else:
            bases.append(getattr(obj, "Base", None))
        if obj.Name not in names:
            names.append(obj.Name)
    helpers = [b.Name for b in bases if b is not None]
    # A pipe that loses its bend gets back the piece that the bend had taken.
    for fitting in (o for o in queue if _type(o) == "PipeConnector"):
        for pipe in fitting.Pipes:
            pipe.OffsetStart = pipe.OffsetEnd = 0
            for other in _fittings(pipe):
                other.touch()
    for name in names:
        doc.removeObject(name)
    for name in helpers:
        helper = doc.getObject(name)
        if helper is not None and not helper.InList:
            doc.removeObject(name)
    for level in levels.values():
        _join_level(level)
    doc.recompute()
    return {"deleted": names}


# ---------------------------------------------------------------------------
# Properties, classes and materials
# ---------------------------------------------------------------------------

_REAL_TYPES = {
    "IfcReal",
    "IfcThermalTransmittanceMeasure",
    "IfcLengthMeasure",
    "IfcPositiveLengthMeasure",
    "IfcAreaMeasure",
    "IfcVolumeMeasure",
    "IfcPositiveRatioMeasure",
    "IfcRatioMeasure",
    "IfcPlaneAngleMeasure",
    "IfcPowerMeasure",
    "IfcMassMeasure",
}
_TEXT_TYPES = {"IfcLabel", "IfcText", "IfcIdentifier"}
_KNOWN_TYPES = {
    "ThermalTransmittance": "IfcThermalTransmittanceMeasure",
    "FireRating": "IfcLabel",
    "AcousticRating": "IfcLabel",
    "Reference": "IfcIdentifier",
}


def _pack_property(name: str, value: Any) -> tuple[str, str]:
    kind = None
    if isinstance(value, dict):
        kind, value = value.get("type"), value.get("value")
        allowed = _REAL_TYPES | _TEXT_TYPES | {"IfcBoolean", "IfcInteger"}
        if kind not in allowed:
            raise BimError(f"{name}: type must be one of {', '.join(sorted(allowed))}")
    if kind is None:
        if isinstance(value, bool):
            kind = "IfcBoolean"
        elif name in _KNOWN_TYPES:
            kind = _KNOWN_TYPES[name]
        elif isinstance(value, int):
            kind = "IfcInteger"
        elif isinstance(value, float):
            kind = "IfcReal"
        elif isinstance(value, str):
            kind = "IfcLabel" if len(value) <= 255 else "IfcText"
        else:
            raise BimError(f"{name}: a value must be text, a number or true/false")
    try:
        if kind == "IfcBoolean":
            if not isinstance(value, bool):
                raise ValueError
            text = "True" if value else "False"
        elif kind == "IfcInteger":
            text = str(int(value))
        elif kind in _REAL_TYPES:
            text = repr(float(value))
        else:
            text = str(value)
    except (TypeError, ValueError) as error:
        raise BimError(f"{name}: {value!r} is not a valid {kind}") from error
    if ";;" in text or ";;" in name:
        raise BimError(f"{name}: ';;' is not allowed")
    return kind, text


@_operation("set_properties", changes=True)
def set_properties(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Set or remove IFC property set values on elements."""
    objects = [_find(doc, n) for n in args.get("ids") or []]
    sets = args.get("property_sets")
    if not objects or not isinstance(sets, dict) or not sets:
        raise BimError("Pass ids and property_sets")
    for obj in objects:
        if not isinstance(getattr(obj, "IfcProperties", None), dict):
            raise BimError(f"{obj.Name} cannot hold IFC properties")
        current = {}
        for key, text in obj.IfcProperties.items():
            name, _, pset = key.partition(";;")
            parts = str(text).split(";;")
            if len(parts) == 3:
                pset, parts = parts[0], parts[1:]
            current[f"{name};;{pset}"] = ";;".join(parts)
        for pset, values in sets.items():
            if not isinstance(values, dict):
                raise BimError(f"{pset} must map property names to values")
            for name, value in values.items():
                key = f"{name};;{pset}"
                if value is None:
                    current.pop(key, None)
                else:
                    current[key] = ";;".join(_pack_property(name, value))
        obj.IfcProperties = current
    return {"elements": {o.Name: _psets(o) for o in objects}}


@_operation("set_ifc_class", changes=True)
def set_ifc_class(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Change the IFC class and predefined type."""
    objects = [_find(doc, n) for n in args.get("ids") or []]
    if not objects:
        raise BimError("Pass the ids of the elements to change")
    for obj in objects:
        if not hasattr(obj, "IfcType"):
            raise BimError(f"{obj.Name} has no IFC class")
        if args.get("ifc_class"):
            wanted = str(args["ifc_class"]).lower().removeprefix("ifc").replace(" ", "")
            options = obj.getEnumerationsOfProperty("IfcType") or []
            match = next(
                (o for o in options if o.lower().replace(" ", "") == wanted), None
            )
            if match is None:
                raise BimError(f"FreeCAD has no IFC class {args['ifc_class']!r}")
            obj.IfcType = match
            _predefined(obj)
        if args.get("predefined_type"):
            _set_enum(obj, "PredefinedType", str(args["predefined_type"]).upper())
        if args.get("classification"):
            obj.StandardCode = str(args["classification"])
    doc.recompute()
    return {
        "elements": [
            {
                "id": o.Name,
                "ifc_class": _ifc(o),
                "predefined_type": getattr(o, "PredefinedType", None) or None,
                "classification": getattr(o, "StandardCode", "") or None,
            }
            for o in objects
        ]
    }


@_operation("set_material", changes=True)
def set_material(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Assign a material, or layers from the outside in, to elements."""
    import Arch

    objects = [_find(doc, n) for n in args.get("ids") or []]
    if not objects or bool(args.get("material")) == bool(args.get("layers")):
        raise BimError("Pass ids, and either material or layers")

    def material(name: str, color: Any = None) -> Any:
        for obj in doc.Objects:
            if _type(obj) == "Material" and obj.Label == name:
                return obj
        made = Arch.makeMaterial(name=name)
        made.Label = name
        if color:
            text = str(color).lstrip("#")
            if not re.fullmatch(r"[0-9a-fA-F]{6}", text):
                raise BimError("color must look like #a0522d")
            made.Color = tuple(int(text[i : i + 2], 16) / 255 for i in (0, 2, 4))
        return made

    if args.get("material"):
        assigned = material(str(args["material"]), args.get("color"))
        for obj in objects:
            obj.Material = assigned
    else:
        layers = args["layers"]
        parts = [material(str(x["material"]), x.get("color")) for x in layers]
        sizes = [_positive(x["thickness"], "layer thickness") for x in layers]
        assigned = Arch.makeMultiMaterial(name=str(args.get("name") or "Layers"))
        assigned.Label = str(args.get("name") or " / ".join(p.Label for p in parts))
        assigned.Names = [p.Label for p in parts]
        assigned.Materials = parts
        assigned.Thicknesses = sizes
        if any(_type(obj) != "Wall" for obj in objects):
            raise BimError("Layers are supported on walls only")
        axes = [_need_axis(obj) for obj in objects]
        for obj in objects:
            obj.Material = assigned
            obj.Width = sum(sizes)
        _rejoin(doc, axes)
    doc.recompute()
    return {"elements": {o.Name: _material(o) for o in objects}}


_PROTECTED = {"Proxy", "Shape", "Base", "Hosts", "Group", "ExpressionEngine", "IfcData"}


@_operation("set_object_properties", changes=True)
def set_object_properties(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Set plain FreeCAD properties that have no tool of their own."""
    obj = _find(doc, args.get("id"))
    if not _kind(obj):
        raise BimError(f"{obj.Name} is not a building element")
    _check_revision(obj, args.get("expected_revision"))
    for name, value in (args.get("values") or {}).items():
        if (
            name not in obj.PropertiesList
            or name.startswith("Mcp")
            or name in _PROTECTED
        ):
            raise BimError(f"{obj.Name} has no editable property {name!r}")
        if "ReadOnly" in obj.getEditorMode(name):
            raise BimError(f"{name} is read-only")
        kind = obj.getTypeIdOfProperty(name)
        if kind == "App::PropertyEnumeration":
            _set_enum(obj, name, str(value))
        elif kind in (
            "App::PropertyLength",
            "App::PropertyDistance",
            "App::PropertyQuantity",
        ):
            setattr(obj, name, _length(value, name))
        elif kind == "App::PropertyAngle":
            setattr(obj, name, _angle(value, name))
        elif kind == "App::PropertyVector":
            setattr(obj, name, V(*[_length(x, name) for x in value]))
        elif isinstance(value, (str, int, float, bool)):
            try:
                setattr(obj, name, value)
            except TypeError as error:
                raise BimError(f"{name}: {error}") from error
        else:
            raise BimError(f"{name} ({kind}) cannot be set with this tool")
    doc.recompute()
    return {"element": _describe(obj)}


# ---------------------------------------------------------------------------
# IFC files
# ---------------------------------------------------------------------------


@contextmanager
def _rule_support() -> Iterator[None]:
    """Let IfcOpenShell check the EXPRESS rules without pytest.

    Its rule checker takes one function from pytest, which adds a message to each
    ``assert``. FreeCAD does not include pytest, so an equivalent is lent to it.
    """
    try:
        import _pytest.assertion.rewrite  # noqa: F401
    except ImportError:
        pass
    else:
        yield
        return

    class AddMessage(ast.NodeTransformer):
        def visit_Assert(self, node: ast.Assert) -> ast.Assert:
            if node.msg is None:
                text = ast.Constant(ast.unparse(node.test))
                node.msg = ast.copy_location(text, node)
            return node

    def rewrite_asserts(mod: ast.Module, **_: Any) -> None:
        AddMessage().visit(mod)

    package = types.ModuleType("_pytest")
    assertion = types.ModuleType("_pytest.assertion")
    rewrite = types.ModuleType("_pytest.assertion.rewrite")
    rewrite.rewrite_asserts = rewrite_asserts  # type: ignore[attr-defined]
    assertion.rewrite = rewrite  # type: ignore[attr-defined]
    package.assertion = assertion  # type: ignore[attr-defined]
    names = {m.__name__: m for m in (package, assertion, rewrite)}
    sys.modules.update(names)
    try:
        yield
    finally:
        for name in names:
            sys.modules.pop(name, None)


def _ifc_messages(path: str, *, strict: bool = False) -> list[str]:
    """Schema errors in an IFC file, without repeats."""
    import ifcopenshell.validate

    logger = ifcopenshell.validate.json_logger()
    with _rule_support() if strict else nullcontext():
        ifcopenshell.validate.validate(path, logger, express_rules=strict)
    seen: dict[str, int] = {}
    for item in logger.statements:
        text = " ".join(str(item.get("message", item)).split())[:300]
        rule = item.get("attribute") if strict else None
        if rule and str(rule) not in text:
            text = f"{rule}: {text}"
        seen[text] = seen.get(text, 0) + 1
    return [t if n == 1 else f"{t} ({n} times)" for t, n in seen.items()]


def _product_counts(model: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for product in model.by_type("IfcProduct"):
        counts[product.is_a()] = counts.get(product.is_a(), 0) + 1
    return counts


@contextmanager
def _axis_fix(exporter: Any, schema: str) -> Iterator[None]:
    """Write wall axes as plain 2D lines, and rebar axes as closed 3D lines.

    FreeCAD 26.3 writes wall axes as 3D curves marked "Curve2D": wrong in IFC4,
    and an entity that IFC2X3 does not have. Rebar uses the same entity and
    leaves out the last side of a closed bar. Round shapes are cut into flat
    faces with a tolerance of 1, which makes a pipe square: use a finer one.
    """
    original, original_curve = exporter.createAxis, exporter.createCurve
    original_product = exporter.createProduct
    original_representation = exporter.getRepresentation

    def create_axis(model: Any, obj: Any, preferences: Any, _delta: Any = None) -> Any:
        axis = _axis(obj)
        if axis is None:
            return None
        scale = preferences["SCALE_FACTOR"]
        points = [
            model.createIfcCartesianPoint((p.x * scale, p.y * scale))
            for p in _trimmed(axis)
        ]
        return model.createIfcShapeRepresentation(
            exporter.getAxisContext(model),
            "Axis",
            "Curve2D",
            [model.createIfcPolyline(points)],
        )

    def create_curve(model: Any, wire: Any, scaling: float = 1.0) -> Any:
        if wire.ShapeType != "Wire" or any(
            hasattr(e.Curve, "Radius") for e in wire.Edges
        ):
            return exporter.createCurveWithArcs(model, wire, scaling)
        points = [v.Point * scaling for v in wire.OrderedVertexes]
        if wire.isClosed():
            points.append(points[0])
        return model.createIfcPolyline(
            [model.createIfcCartesianPoint(tuple(p)) for p in points]
        )

    def create_product(*args: Any, **kwargs: Any) -> Any:
        position = list(signature(original_product).parameters).index("ifctype")
        if len(args) > position:
            items = list(args)
            items[position] = _class_in(schema, items[position])
            return original_product(*items, **kwargs)
        kwargs["ifctype"] = _class_in(schema, kwargs["ifctype"])
        return original_product(*args, **kwargs)

    exporter.createAxis = create_axis
    exporter.createCurve = create_curve

    def get_representation(*args: Any, **kwargs: Any) -> Any:
        bound = signature(original_representation).bind(*args, **kwargs)
        if "tessellation" not in bound.arguments:
            # Bends need many more triangles than straight parts.
            bend = _type(bound.arguments.get("obj")) == "PipeConnector"
            kwargs["tessellation"] = 0.15 if bend else 0.07
        return original_representation(*args, **kwargs)

    exporter.createProduct = create_product
    exporter.getRepresentation = get_representation
    try:
        yield
    finally:
        exporter.createAxis = original
        exporter.createCurve = original_curve
        exporter.createProduct = original_product
        exporter.getRepresentation = original_representation


def _class_in(schema: str, name: str | None) -> str:
    """The class itself, or its closest parent class that the schema has.

    IFC2X3 has no IfcBoiler or IfcPipeSegment; there a boiler is an
    IfcEnergyConversionDevice and a pipe an IfcFlowSegment.
    """
    from ifcopenshell import ifcopenshell_wrapper

    if not name or schema == "IFC4":
        return name or "IfcProduct"
    target = ifcopenshell_wrapper.schema_by_name(schema)
    known = {d.name() for d in target.entities()}
    if name in known:
        return name
    try:
        schemas = ifcopenshell_wrapper.schema_by_name("IFC4")
        entity: Any = schemas.declaration_by_name(name).as_entity()
    except RuntimeError:
        return name
    while entity is not None:
        same: Any = (
            target.declaration_by_name(entity.name())
            if (entity.name() in known)
            else None
        )
        if same is not None and not same.as_entity().is_abstract():
            return str(entity.name())
        entity = entity.supertype()
    return "IfcBuildingElementProxy"


_GUID_NAMESPACE = uuid.UUID("6f0c5f3e-3c0b-4c39-8f3a-0f5a7c0b1d10")


def _stable_guid(source: str) -> str:
    """The same IFC GlobalId for the same text."""
    import ifcopenshell.guid

    return str(ifcopenshell.guid.compress(uuid.uuid5(_GUID_NAMESPACE, source).hex))


def _finish_ifc(model: Any, expected: list[Any], scale: float) -> None:
    """Repair what FreeCAD's exporter leaves out."""
    products = {p.GlobalId: p for p in model.by_type("IfcProduct")}
    uids = {o.Name: (getattr(o, "IfcData", None) or {}).get("IfcUID") for o in expected}

    for representation in model.by_type("IfcShapeRepresentation"):
        # Rebar has the right geometry under the wrong name.
        if all(i.is_a("IfcSweptDiskSolid") for i in representation.Items):
            representation.RepresentationType = "AdvancedSweptSolid"
            for item in representation.Items:
                line = item.Directrix
                parts = getattr(line, "Segments", None) or line.Points[1:]
                item.StartParam, item.EndParam = 0.0, float(len(parts))
    for obj in expected:
        bar = products.get(uids[obj.Name])
        if bar is not None and bar.is_a("IfcReinforcingBar"):
            size = float(obj.Diameter) * scale
            bar.NominalDiameter = size
            bar.CrossSectionArea = math.pi * size**2 / 4
            if model.schema == "IFC2X3":
                role = str(getattr(obj, "PredefinedType", ""))
                known = role in ("MAIN", "LIGATURE", "SHEAR", "EDGE")
                bar.BarRole = role if known else "NOTDEFINED"
    # The exporter knows only the general class for furniture.
    if model.schema != "IFC2X3":
        from ifcopenshell.util.schema import reassign_class

        for obj in expected:
            product = products.get(uids[obj.Name])
            if (
                product is not None
                and _ifc(obj) == "IfcFurniture"
                and product.is_a() == "IfcFurnishingElement"
            ):
                product = reassign_class(model, product, "IfcFurniture")
                role = str(getattr(obj, "PredefinedType", "") or "NOTDEFINED")
                product.PredefinedType = role
                products[product.GlobalId] = product
    # The exporter writes these sizes in mm into a file in metres, or not at all.
    for obj in expected:
        product = products.get(uids[obj.Name])
        if product is not None and product.is_a() in ("IfcDoor", "IfcWindow"):
            product.OverallWidth = float(obj.Width) * scale
            product.OverallHeight = float(obj.Height) * scale
    if model.schema == "IFC2X3":
        for assembly in model.by_type("IfcElementAssembly"):
            assembly.PredefinedType = assembly.PredefinedType or "NOTDEFINED"
        for product in model.by_type("IfcStair") + model.by_type("IfcRoof"):
            product.ShapeType = product.ShapeType or "NOTDEFINED"
        # IFC2X3 allows one product per placement; the exporter shares them.
        used = set()
        for product in products.values():
            place = product.ObjectPlacement
            if place is None:
                continue
            if place.id() in used:
                product.ObjectPlacement = model.create_entity(
                    "IfcLocalPlacement", place.PlacementRelTo, place.RelativePlacement
                )
            used.add(place.id())
    # A plain opening is written twice: once unused, once cutting the wall.
    plain = [o for o in expected if _ifc(o) == "IfcOpeningElement"]
    for obj in plain:
        unused = products.get(uids[obj.Name])
        wall = products.get(uids.get(obj.Hosts[0].Name)) if obj.Hosts else None
        if unused is None or wall is None or unused.VoidsElements:
            continue
        for relation in wall.HasOpenings:
            cut = relation.RelatedOpeningElement
            if cut.Name == obj.Label and not cut.HasFillings:
                for link in list(model.get_inverse(unused)):
                    if link.is_a("IfcRelContainedInSpatialStructure"):
                        rest = [x for x in link.RelatedElements if x != unused]
                        if rest:
                            link.RelatedElements = rest
                        else:
                            model.remove(link)
                guid = unused.GlobalId
                model.remove(unused)
                cut.GlobalId = guid
                break
    # Doors and windows are not linked to their openings, and those openings get
    # a new GlobalId in each export.
    history = model.by_type("IfcProject")[0].OwnerHistory
    for obj in expected:
        filling = products.get(uids[obj.Name])
        hosts = getattr(obj, "Hosts", None) or []
        if obj in plain or filling is None or not hosts:
            continue
        for host in hosts:
            wall = products.get(uids.get(host.Name))
            cuts = [r.RelatedOpeningElement for r in wall.HasOpenings] if wall else []
            for cut in cuts:
                if wall is None or cut.Name != obj.Label or cut.HasFillings:
                    continue
                source = f"{wall.GlobalId} {filling.GlobalId}"
                cut.GlobalId = _stable_guid(f"{source} opening")
                model.create_entity(
                    "IfcRelFillsElement",
                    GlobalId=_stable_guid(f"{source} filling"),
                    OwnerHistory=history,
                    RelatingOpeningElement=cut,
                    RelatedBuildingElement=filling,
                )
                break
    # So do the openings that cut a wall at a sloped roof.
    for obj in expected:
        roof = _roof_of(obj) if _type(obj) == "Wall" else None
        wall = products.get(uids[obj.Name])
        if roof is None or wall is None:
            continue
        for relation in wall.HasOpenings:
            cut = relation.RelatedOpeningElement
            if cut.Name == roof.Label and not cut.HasFillings:
                cut.GlobalId = _stable_guid(f"{wall.GlobalId} {roof.Name} opening")
    # The project gets a new GlobalId in each export.
    document: Any = FreeCAD.ActiveDocument
    project = next(
        (o for o in document.Objects if _is_container(o) == "project"),
        None,
    )
    if project is not None:
        data = dict(getattr(project, "IfcData", None) or {})
        entity = model.by_type("IfcProject")[0]
        if data.get("IfcUID"):
            entity.GlobalId = data["IfcUID"]
        else:
            project.IfcData = {**data, "IfcUID": entity.GlobalId}
    # Layered materials are not exported.
    materials = {m.Name: m for m in model.by_type("IfcMaterial")}
    sets: dict[str, Any] = {}
    for obj in expected:
        product = products.get(uids[obj.Name])
        layered: Any = getattr(obj, "Material", None)
        if (
            product is None
            or layered is None
            or _type(layered) != "MultiMaterial"
            or any(a.is_a("IfcRelAssociatesMaterial") for a in product.HasAssociations)
        ):
            continue
        if layered.Name not in sets:
            layers = []
            for part, size in zip(layered.Materials, layered.Thicknesses, strict=True):
                if part.Label not in materials:
                    materials[part.Label] = model.create_entity(
                        "IfcMaterial", Name=part.Label
                    )
                layers.append(
                    model.create_entity(
                        "IfcMaterialLayer",
                        Material=materials[part.Label],
                        LayerThickness=float(size) * scale,
                    )
                )
            sets[layered.Name] = model.create_entity(
                "IfcMaterialLayerSet", MaterialLayers=layers, LayerSetName=layered.Label
            )
        axis = _axis(obj)
        usage = model.create_entity(
            "IfcMaterialLayerSetUsage",
            ForLayerSet=sets[layered.Name],
            LayerSetDirection="AXIS2",
            DirectionSense="POSITIVE",
            OffsetFromReferenceLine=(axis.low if axis else 0.0) * scale,
        )
        model.create_entity(
            "IfcRelAssociatesMaterial",
            GlobalId=_stable_guid(f"{product.GlobalId} material"),
            OwnerHistory=product.OwnerHistory,
            RelatedObjects=[product],
            RelatingMaterial=usage,
        )


@_operation("export_ifc", changes=False)
def export_ifc(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Export the building to IFC, read the file back and compare it."""
    import ifcopenshell
    from importers import exportIFC

    path = str(args.get("file_path") or "")
    if not path.lower().endswith(".ifc"):
        raise BimError("file_path must end with .ifc")
    schema = str(args.get("schema") or "IFC4").upper()
    if schema not in ("IFC4", "IFC2X3"):
        raise BimError("schema must be IFC4 or IFC2X3")
    broken = _broken(doc)
    if broken:
        raise BimError(f"Repair these objects first: {', '.join(broken)}")
    expected = _elements(doc)
    if args.get("levels"):
        roots = [_level(doc, x) for x in args["levels"]]
        expected = [o for o in expected if _level_of(o) in roots]
    else:
        roots = [o for o in doc.Objects if _is_container(o) and _parent(o) is None]
        roots += [o for o in expected if _level_of(o) is None and _type(o) != "Window"]
    if not expected:
        raise BimError("There are no building elements to export")
    preferences = {
        **exportIFC.getPreferences(),
        "SCHEMA": schema,
        "STORE_UID": True,  # keeps GlobalIds the same in every export
        "EXPORT_2D": False,
        "EXPORT_MODEL": "arch",
    }
    with _axis_fix(exportIFC, schema):
        exportIFC.export(roots, path, preferences=preferences)
    model = ifcopenshell.open(path)
    _finish_ifc(model, expected, preferences["SCALE_FACTOR"])
    model.write(path)
    model = ifcopenshell.open(path)
    products = {p.GlobalId: p for p in model.by_type("IfcProduct")}
    missing, changed = [], []
    for obj in expected:
        guid = (getattr(obj, "IfcData", None) or {}).get("IfcUID")
        product = products.get(guid)
        if product is None:
            missing.append({"id": obj.Name, "name": obj.Label, "ifc_class": _ifc(obj)})
        elif not product.is_a(_class_in(schema, _ifc(obj))):
            changed.append(
                {"id": obj.Name, "expected": _ifc(obj), "exported": product.is_a()}
            )
    errors = _ifc_messages(path)
    return {
        "file_path": path,
        "schema": model.schema,
        "complete": not missing and not changed,
        "valid": not errors,
        "exported": _product_counts(model),
        "missing": missing,
        "class_changed": changed,
        "schema_errors": errors[:50],
        **(
            {"not_exported": "Elements of imported IFC files are not in this file"}
            if _imported_projects(doc)
            else {}
        ),
    }


def _imported_projects(doc: Any) -> list[Any]:
    return [o for o in doc.Objects if _is_imported(o) and o.Class == "IfcProject"]


_SPATIAL = ("IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey")


def _imported_products(project: Any) -> list[Any]:
    return [
        o
        for o in project.OutListRecursive
        if _is_imported(o) and o.Class not in _SPATIAL and "Shape" in o.PropertiesList
    ]


def _imported_class(obj: Any) -> str:
    return str(obj.Class)


def _imported_level(obj: Any) -> Any:
    return next(
        (
            o
            for o in obj.InListRecursive
            if _is_imported(o) and o.Class == "IfcBuildingStorey"
        ),
        None,
    )


def _imported_psets(obj: Any) -> dict[str, dict[str, Any]]:
    """Property sets, read from the imported file."""
    from ifcopenshell.util import element as ifc_element
    from nativeifc import ifc_tools

    try:
        element = ifc_tools.get_ifc_element(obj)
        sets = ifc_element.get_psets(element) if element else {}
    except Exception as error:
        raise BimError(
            f"Cannot read the properties of {obj.Name}; is the IFC file still at "
            f"the place it was imported from? ({error})"
        ) from error
    return {
        name: {k: v for k, v in values.items() if k != "id"}
        for name, values in sets.items()
    }


def _describe_imported(obj: Any) -> dict[str, Any]:
    """An element of an imported file: a shape with its IFC data."""
    level = _imported_level(obj)
    data: dict[str, Any] = {
        "id": obj.Name,
        "name": obj.Label,
        "kind": "imported",
        "ifc_class": obj.Class,
        "level": level.Name if level else None,
        "global_id": getattr(obj, "GlobalId", None),
    }
    if not obj.Shape.isNull() and obj.Shape.BoundBox.isValid():
        box = obj.Shape.BoundBox
        data["box"] = [
            _xyz(V(box.XMin, box.YMin, box.ZMin)),
            _xyz(V(box.XMax, box.YMax, box.ZMax)),
        ]
        # The importer adds the faces of doors and windows to their wall.
        volume = sum(solid.Volume for solid in obj.Shape.Solids)
        data["volume_m3"] = _r(volume / 1e9, 4)
    return data


def _imported_element(obj: Any) -> dict[str, Any]:
    if obj.Class == "IfcProject":
        return _describe_import(obj)
    if "Shape" not in obj.PropertiesList:
        return {"id": obj.Name, "name": obj.Label, "ifc_class": obj.Class}
    data = _describe_imported(obj)
    data["predefined_type"] = getattr(obj, "PredefinedType", None) or None
    data["property_sets"] = _imported_psets(obj)
    return data


def _describe_import(project: Any) -> dict[str, Any]:
    """An imported file: its levels and the number of elements by class."""
    inside = [o for o in project.OutListRecursive if _is_imported(o)]
    products = _imported_products(project)
    counts: dict[str, int] = {}
    for obj in products:
        counts[obj.Class] = counts.get(obj.Class, 0) + 1
    levels = [o for o in inside if o.Class == "IfcBuildingStorey"]
    return {
        "id": project.Name,
        "name": project.Label,
        "file_path": getattr(project, "IfcFilePath", None),
        "schema": getattr(project, "Schema", None),
        "levels": [
            {"id": o.Name, "name": o.Label, "elevation": _r(float(o.Elevation))}
            for o in sorted(levels, key=lambda o: float(o.Elevation))
        ],
        "elements": counts,
    }


@_operation("import_ifc", changes=True)
def import_ifc(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Add an IFC file to the document with FreeCAD's own importer."""
    import ifcopenshell

    path = str(args.get("file_path") or "")
    try:
        model = ifcopenshell.open(path)
    except Exception as error:
        raise BimError(f"Cannot read {path!r} as IFC: {error}") from error
    if not model.by_type("IfcProject"):
        raise BimError(f"{path!r} has no IfcProject")
    warnings = []
    same = [p.Name for p in _imported_projects(doc) if p.IfcFilePath == path]
    if same:
        warnings.append(f"This file is already in the document as {', '.join(same)}")
    before = {o.Name for o in doc.Objects}
    try:
        from nativeifc import ifc_import

        # Strategy 2 loads all elements, shape mode 0 their full geometry.
        ifc_import.insert(
            path,
            doc.Name,
            strategy=2,
            shapemode=0,
            switchwb=False,
            silent=True,
            singledoc=False,
        )
    except Exception as error:
        raise BimError(
            f"FreeCAD's own IFC importer failed ({type(error).__name__}: {error}). "
            "It needs FreeCAD 26.3 or later"
        ) from error
    projects = [p for p in _imported_projects(doc) if p.Name not in before]
    if not projects:
        raise BimError("FreeCAD's IFC importer added nothing to the document")
    project = projects[0]
    products = _imported_products(project)
    # Rooms are read, but FreeCAD's importer leaves their shape out.
    empty = [o for o in products if o.Shape.isNull() or not o.Shape.Faces]
    empty = [o for o in empty if o.Class != "IfcSpace"]
    if empty:
        names = ", ".join(f"{o.Name} ({o.Label})" for o in empty[:20])
        warnings.append(f"{len(empty)} elements have no geometry: {names}")
    if len(before) == 0 and FreeCAD.GuiUp:
        with suppress(Exception):
            import FreeCADGui

            view = FreeCADGui.getDocument(doc.Name).activeView()
            view.viewIsometric()
            view.fitAll()
    return {
        "imported": _describe_import(project),
        "editable": "None of these elements. They are fixed shapes with their IFC "
        "data; new elements can be built next to them",
        "warnings": warnings,
    }


@_operation("validate_ifc", changes=False)
def validate_ifc(_doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Check an IFC file against its schema and, if asked, its rules."""
    import ifcopenshell

    strict = bool(args.get("strict"))

    path = str(args.get("file_path") or "")
    try:
        model = ifcopenshell.open(path)
    except Exception as error:
        raise BimError(f"Cannot read {path!r} as IFC: {error}") from error
    errors = _ifc_messages(path, strict=strict)
    return {
        "file_path": path,
        "schema": model.schema,
        "checked": "schema and rules" if strict else "schema",
        "valid": not errors,
        "schema_errors": errors[:50],
        "elements": _product_counts(model),
    }


# Arguments of each operation besides doc_name and dry_run. A misspelled argument
# must not be ignored, and in a batch only this check can notice it.
_ARGUMENTS = {
    "capabilities": "",
    "get_structure": "elements",
    "get_element": "id",
    "query": "ifc_class level name_contains where imported limit offset",
    "get_selection": "",
    "get_quantities": "level",
    "get_areas": "",
    "check_layout": "level",
    "get_plan_view": "level ids dpi",
    "create_project": "name site building levels",
    "add_level": "name elevation height building",
    "update_level": "id name elevation height resize_walls",
    "assign_to_level": "ids level shift",
    "create_layout": "rooms doors windows level outer_thickness inner_thickness height",
    "update_room": "id side distance",
    "create_space": "point outline name number use target_area level height",
    "update_space": "id name number use target_area height",
    "create_grid": "x_spacings y_spacings origin name",
    "create_walls": "walls outline path thickness height align level",
    "update_wall": "id start end length thickness height align name move_connected expected_revision",
    "move_walls": "ids vector move_connected",
    "add_opening": "wall kind offset center width height sill preset name",
    "update_opening": "id offset center width height sill wall name expected_revision",
    "create_slab": "outline holes thickness top_offset base_slab level name",
    "create_column": "points width depth height rotation profile level name",
    "create_beam": "start end width height top profile level name",
    "create_pipe": "path kind diameter width height wall_thickness level name",
    "create_equipment": "ifc_class point size rotation base level name",
    "find_furniture": "query",
    "update_bill_of_materials": "prices currency",
    "place_furniture": "item point room side position gap rotation base ifc_class level name",
    "create_curtain_wall": "start end height base panel_width panel_height mullion level name",
    "create_panel": "outline start end height thickness base level name",
    "create_truss": "start end height end_height base sections member level name",
    "create_frame": "path closed profile width height level name",
    "create_rebar": "host kind face amount spacing diameter cover direction name",
    "update_structure": "id profile outline holes thickness top_offset start end top point width depth height rotation name expected_revision",
    "create_roof": "kind outline angle thickness overhang base ridge low_side fit_walls level name",
    "fit_walls_to_roof": "roof walls",
    "create_stairs": "start direction width length height steps railings level name",
    "move": "ids vector dz",
    "copy": "ids vector to_level from_level",
    "delete": "ids with_contents",
    "set_properties": "ids property_sets",
    "set_ifc_class": "ids ifc_class predefined_type classification",
    "set_material": "ids material color layers name",
    "set_object_properties": "id values expected_revision",
    "apply_changes": "changes",
    "export_ifc": "file_path schema levels",
    "import_ifc": "file_path",
    "validate_ifc": "file_path strict",
}


def _check_arguments(operation: str, args: dict[str, Any]) -> None:
    known = _ARGUMENTS[operation].split()
    unknown = [k for k in args if k not in known]
    if unknown:
        raise BimError(
            f"{operation} has no argument {', '.join(unknown)}; "
            f"it accepts {', '.join(known) or 'none'}"
        )


# ---------------------------------------------------------------------------
# Batches
# ---------------------------------------------------------------------------


@_operation("apply_changes", changes=True)
def apply_changes(doc: Any, args: dict[str, Any]) -> dict[str, Any]:
    """Run several operations as one undo step."""
    items = args.get("changes") or []
    if not items or len(items) > 100:
        raise BimError("changes needs 1 to 100 operations")
    results: list[Any] = []

    def resolve(value: Any) -> Any:
        """Replace "$0.walls.1.id" with a value from an earlier result."""
        if isinstance(value, str) and re.match(r"\$\d+\.", value):
            head, *path = value[1:].split(".")
            try:
                current = results[int(head)]
                for key in path:
                    current = (
                        current[int(key)] if isinstance(current, list) else current[key]
                    )
            except (IndexError, KeyError, ValueError, TypeError) as error:
                raise BimError(f"{value!r} does not match an earlier result") from error
            return current
        if isinstance(value, list):
            return [resolve(v) for v in value]
        if isinstance(value, dict):
            return {k: resolve(v) for k, v in value.items()}
        return value

    for i, item in enumerate(items):
        name = item.get("operation") if isinstance(item, dict) else None
        name = str(name or "").removeprefix("bim_")
        name = {"add_door": "add_opening", "add_window": "add_opening"}.get(name, name)
        entry = _OPERATIONS.get(name)
        if entry is None or not entry[1] or name in ("apply_changes", "import_ifc"):
            allowed = sorted(
                n
                for n, (_, changes) in _OPERATIONS.items()
                if changes and n not in ("apply_changes", "import_ifc")
            )
            raise BimError(
                f"changes[{i}]: operation must be one of {', '.join(allowed)}"
            )
        try:
            arguments = resolve(item.get("args") or {})
            arguments = {k: v for k, v in arguments.items() if v is not None}
            if str(item.get("operation")).endswith("add_door"):
                arguments = {**arguments, "kind": "door"}
            _check_arguments(name, arguments)
            results.append(entry[0](doc, arguments))
            _refresh_spaces(doc)
        except BimError as error:
            raise BimError(f"changes[{i}] ({name}): {error}") from error
    return {"results": results}


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


@_operation("capabilities", changes=False)
def capabilities(doc: Any, _args: dict[str, Any]) -> dict[str, Any]:
    """Versions and what works in this FreeCAD."""
    import Arch

    info: dict[str, Any] = {
        "freecad_version": ".".join(FreeCAD.Version()[:3]),
        "api_version": BIM_API_VERSION,
        "gui": bool(FreeCAD.GuiUp),
        "document": doc.Name if doc else None,
        "units": "mm; strings such as '3 m' are accepted",
        "operations": sorted(_OPERATIONS),
        "window_presets": list(Arch.WindowPresets),
        "roof_kinds": ["hip", "gable", "shed", "flat"],
        "element_classes": _CLASSES,
    }
    with suppress(Exception):
        import ArchProfile

        families: dict[str, str] = {}
        for preset in ArchProfile.readPresets():
            families.setdefault(str(preset[1]), str(preset[2]))
        info["profile_families"] = families  # one example of each
    try:
        import ifcopenshell

        version = str(ifcopenshell.version)
        info["ifcopenshell_version"] = version
        info["ifc_export"] = True
        info["ifc_import"] = _can_import(ifcopenshell)
    except ImportError:
        info["ifcopenshell_version"] = None
        info["ifc_export"] = False
        info["ifc_import"] = False
    info["notes"] = [
        "Elements of an imported IFC file are fixed shapes. Create editable ones "
        "with the other tools."
    ]
    return info


def _can_import(ifcopenshell: Any) -> bool:
    """Builds before the 26.3 release use a part that IfcOpenShell 0.9 dropped."""
    try:
        from nativeifc import ifc_tools

        source = Path(str(ifc_tools.__file__)).read_text(encoding="utf-8")
        entity = ifcopenshell.file(schema="IFC4").create_entity("IfcWall")
    except Exception:
        return False
    return "wrapped_data" not in source or hasattr(entity, "wrapped_data")


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def _state(obj: Any) -> dict[str, Any]:
    """Everything a change report compares."""
    data = {**_describe(obj), "material": _material(obj), "properties": _psets(obj)}
    if hasattr(obj, "Placement"):
        data["placement"] = [round(v, 3) for v in obj.Placement.toMatrix().A]
    return data


def _snapshot(doc: Any) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for obj in doc.Objects:
        if _is_imported(obj):
            if obj.Class == "IfcProject":
                result[obj.Name] = {"name": obj.Label}
        elif _kind(obj):
            try:
                result[obj.Name] = _state(obj)
            except Exception:
                result[obj.Name] = {"name": obj.Label, "unreadable": True}
        elif _is_container(obj) or "McpGridX" in obj.PropertiesList:
            result[obj.Name] = {
                "name": obj.Label,
                "elevation": _r(_elevation(obj)),
                "height": _r(getattr(obj, "Height", 0) or 0),
            }
    return result


def _difference(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """The values that differ, as {"was": ..., "now": ...}."""
    keys = [k for k in {**before, **after} if before.get(k) != after.get(k)]
    # These only repeat other values, or are too long to be useful in a report.
    long = [k for k in ("outline", "placement") if k in keys]
    short = [k for k in keys if k not in long]
    was: dict[str, Any] = {}
    now: dict[str, Any] = {}
    for key in short:
        old, new = before.get(key), after.get(key)
        if key == "properties":
            old, new = old or {}, new or {}
            sets = [n for n in {**old, **new} if old.get(n) != new.get(n)]
            old, new = ({n: side.get(n) for n in sets} for side in (old, new))
        was[key], now[key] = old, new
    result: dict[str, Any] = {"was": was, "now": now} if short else {}
    if not short:
        result["moved" if long == ["placement"] else "reshaped"] = True
    return result


def _named(value: Any) -> set[str]:
    """All texts in the arguments: the elements that were asked for."""
    if isinstance(value, str):
        return {value}
    items = value.values() if isinstance(value, dict) else value
    if not isinstance(value, (dict, list, tuple)):
        return set()
    return set().union(*(_named(v) for v in items))


def _broken(doc: Any) -> dict[str, Any]:
    result = {}
    for obj in doc.Objects:
        if _is_imported(obj):
            continue  # the file's own geometry; reported by import_ifc
        if obj.isDerivedFrom("Spreadsheet::Sheet"):
            continue  # a mistyped formula does not damage the building
        # A plain opening has no shape of its own, so openings are not checked.
        empty = (
            _kind(obj) not in (None, "opening")
            and obj.isDerivedFrom("Part::Feature")
            and obj.Shape.isNull()
        )
        if empty or any(s in ("Invalid", "Error") for s in obj.State):
            result[obj.Name] = obj
    return result


def _document(args: dict[str, Any], *, required: bool = True) -> Any:
    name, doc = args.pop("doc_name", None), None
    if name:
        if name not in FreeCAD.listDocuments():
            raise BimError(f"No open document {name!r}")
        doc = FreeCAD.getDocument(name)
    else:
        doc = FreeCAD.ActiveDocument
    if doc is None:
        if required:
            raise BimError("No document is open; create one first")
        return None
    if FreeCAD.ActiveDocument is None or FreeCAD.ActiveDocument.Name != doc.Name:
        FreeCAD.setActiveDocument(doc.Name)  # Arch works on the active document
    return doc


def dispatch(version: int, operation: str, args: dict[str, Any]) -> Any:
    """Dispatch an explicitly supported BIM operation for a compatible client."""
    if version != BIM_API_VERSION:
        direction = "older" if version > BIM_API_VERSION else "newer"
        raise RuntimeError(
            f"Incompatible BIM interface: the Robust MCP Bridge is {direction} "
            f"than the MCP server (bridge API {BIM_API_VERSION}, server API "
            f"{version}). Install compatible server and workbench releases, "
            "then restart FreeCAD"
        )
    entry = _OPERATIONS.get(operation)
    if entry is None:
        raise BimError(f"Unknown BIM operation: {operation!r}")
    if not isinstance(args, dict):
        raise BimError("BIM operation arguments must be an object")
    args = dict(args)
    function, changes = entry
    doc = _document(args, required=operation not in ("capabilities", "validate_ifc"))
    _check_arguments(
        operation, {k: v for k, v in args.items() if not (changes and k == "dry_run")}
    )
    if doc is not None and any("Touched" in o.State for o in doc.Objects):
        doc.recompute()  # after an undo or a manual edit shapes can be out of date
    if not changes:
        return function(doc, args)
    return _run_change(doc, operation, function, args)


def _run_change(
    doc: Any, operation: str, function: Callable[..., Any], args: dict[str, Any]
) -> dict[str, Any]:
    """Run a change as one transaction and report every affected element."""
    dry_run = bool(args.pop("dry_run", False))
    asked_args = dict(args)  # an operation may take items out of args
    if not doc.UndoMode:
        doc.UndoMode = 1  # needed to roll back; off by default without a GUI
    before, broken = _snapshot(doc), set(_broken(doc))
    doc.openTransaction("BIM " + operation.replace("_", " "))
    try:
        result = function(doc, args)
        doc.recompute()
        warnings = [*_refit_walls(doc), *_refresh_spaces(doc)]
        now_broken = {n: o for n, o in _broken(doc).items() if n not in broken}
        if now_broken:
            names = ", ".join(f"{n} ({o.Label})" for n, o in now_broken.items())
            raise BimError(f"FreeCAD could not build: {names}. Nothing was changed")
        after = _snapshot(doc)
        labels = {n: doc.getObject(n).Label for n in after}
    except BaseException:
        doc.abortTransaction()
        doc.recompute()
        raise
    if dry_run:
        doc.abortTransaction()
        doc.recompute()
    else:
        doc.commitTransaction()
        if FreeCAD.GuiUp:
            _show(doc, before, after)
    result = result if isinstance(result, dict) else {"result": result}
    asked = _named(asked_args)
    changed: list[dict[str, Any]] = []
    for n in after:
        if n not in before or before[n] == after[n]:
            continue
        item: dict[str, Any] = {"id": n, "name": labels[n]}
        if n not in asked and before[n].get("name") not in asked:
            item["indirect"] = True
        if len(changed) < MAX_DETAILS:
            item |= _difference(before[n], after[n])
        changed.append(item)
    result["changes"] = {
        "created": [{"id": n, "name": labels[n]} for n in after if n not in before],
        "changed": changed,
        "deleted": [n for n in before if n not in after],
    }
    result["warnings"] = [*result.get("warnings", []), *warnings]
    if not any(result["changes"].values()) and "sheet" not in result:
        result["warnings"].append("Nothing changed; check the arguments")
    if dry_run:
        result["dry_run"] = "Nothing was kept"
    return result


def _show(doc: Any, before: dict[str, Any], after: dict[str, Any]) -> None:
    """Fit the view once, when the first elements appear."""
    if not after or any(_kind(doc.getObject(n)) for n in before if doc.getObject(n)):
        return
    if any(_kind(doc.getObject(n)) for n in after):
        with suppress(Exception):
            import FreeCADGui

            view = FreeCADGui.getDocument(doc.Name).activeView()
            view.viewIsometric()
            view.fitAll()


__all__ = ["BIM_API_VERSION", "BimError", "dispatch"]
