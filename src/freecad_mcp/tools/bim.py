# mypy: disable-error-code="empty-body"
"""BIM tools for FreeCAD Robust MCP Server.

These tools design buildings step by step in the open FreeCAD document:
levels, walls, doors, windows, slabs, roofs, stairs, rooms and their IFC data.
Every change is one undo step and leaves the rest of the building in place.

The implementation is installed with the FreeCAD bridge (``bim_runtime.py``).
Requests use a versioned, allowlisted dispatcher inside FreeCAD, like the CAM
tools. A tool here is only a signature and a description: its arguments are
passed on under the same names.
"""

import json
from collections.abc import Awaitable, Callable
from functools import wraps
from inspect import signature
from typing import Any, Literal, NotRequired

from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, ImageContent, TextContent
from pydantic import ConfigDict
from typing_extensions import TypedDict

from freecad_mcp.tools._registration import file_tool

BIM_TIMEOUT_MS = 600_000
BIM_API_VERSION = 1

Length = float | str
"""Millimetres, or text with a unit such as "3.2 m"."""

Point = list[float | str] | str
"""[x, y] in plan, or a grid reference such as "B2"."""

Side = Literal["north", "south", "east", "west"]
Align = Literal["Center", "Left", "Right"]

_STRICT = ConfigDict(extra="forbid")


class WallSegment(TypedDict):
    """One straight wall."""

    __pydantic_config__ = _STRICT  # type: ignore[misc]
    start: Point
    end: Point
    thickness: NotRequired[Length]
    height: NotRequired[Length]
    align: NotRequired[Align]
    name: NotRequired[str]


class LevelSpec(TypedDict):
    """One storey."""

    __pydantic_config__ = _STRICT  # type: ignore[misc]
    name: str
    height: NotRequired[Length]
    elevation: NotRequired[Length]


class RoomSpec(TypedDict):
    """One room: an outline, or the origin (min X, min Y) and size [x, y]."""

    __pydantic_config__ = _STRICT  # type: ignore[misc]
    name: str
    origin: NotRequired[Point]
    size: NotRequired[list[Length]]
    outline: NotRequired[list[Point]]
    number: NotRequired[str]
    use: NotRequired[str]
    target_area: NotRequired[float]


class LayoutOpening(TypedDict):
    """A door or window placed by room name."""

    __pydantic_config__ = _STRICT  # type: ignore[misc]
    room: NotRequired[str]
    between: NotRequired[list[str]]
    side: NotRequired[Side]
    position: NotRequired[Length]
    width: NotRequired[Length]
    height: NotRequired[Length]
    sill: NotRequired[Length]
    preset: NotRequired[str]
    name: NotRequired[str]


class MaterialLayer(TypedDict):
    """One layer of a wall."""

    __pydantic_config__ = _STRICT  # type: ignore[misc]
    material: str
    thickness: Length
    color: NotRequired[str]


class ItemPrice(TypedDict):
    """The price of an item in the bill of materials."""

    __pydantic_config__ = _STRICT  # type: ignore[misc]
    item: str
    size: NotRequired[str]
    price: float
    per: NotRequired[Literal["m2", "m3", "m", "pc"]]


class Condition(TypedDict):
    """A test on an element, for example thickness >= 200."""

    __pydantic_config__ = _STRICT  # type: ignore[misc]
    field: str
    op: NotRequired[Literal["=", "!=", "<", "<=", ">", ">="]]
    value: float | str | bool


class Change(TypedDict):
    """One operation of a batch."""

    __pydantic_config__ = _STRICT  # type: ignore[misc]
    operation: str
    args: dict[str, Any]


def build_bim_code(operation: str, args: dict[str, Any]) -> str:
    """Build a versioned BIM dispatcher call with JSON-encoded arguments."""
    payload = json.dumps(args)
    return (
        "import json as _json\n"
        "if '_robust_mcp_bim_dispatch' not in globals():\n"
        "    raise RuntimeError('BIM requires an updated Robust MCP Bridge; "
        "install the workbench with BIM support and restart FreeCAD')\n"
        f"_result_ = _robust_mcp_bim_dispatch({BIM_API_VERSION!r}, "
        f"{operation!r}, _json.loads({payload!r}))\n"
    )


_CLEAN_PREFIXES = (
    "RuntimeError: BIM requires",
    "RuntimeError: Incompatible BIM interface",
)


def _error(result: Any) -> ToolError:
    """Pass on expected errors as one line and anything else with its traceback."""
    detail = (result.error_traceback or result.stderr or "BIM operation failed").strip()
    lines = detail.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        name, separator, message = lines[i].partition(": ")
        if separator and name.rpartition(".")[2] == "BimError":
            return ToolError("\n".join([message, *lines[i + 1 :]]))
        if lines[i].startswith(_CLEAN_PREFIXES):
            return ToolError(message)
    return ToolError(f"{lines[-1]}\n\n{detail}")


def register_bim_tools(mcp: Any, get_bridge: Callable[[], Awaitable[Any]]) -> None:
    """Register BIM tools with the Robust MCP Server.

    Args:
        mcp: The MCPServer instance.
        get_bridge: Async function to get the active bridge.
    """

    async def run(operation: str, args: dict[str, Any]) -> Any:
        bridge = await get_bridge()
        given = {k: v for k, v in args.items() if v is not None}
        code = build_bim_code(operation, given)
        result = await bridge.execute_python(code, timeout_ms=BIM_TIMEOUT_MS)
        if result.success:
            return result.result
        raise _error(result)

    def forward(function: Any) -> Any:
        """Give a declared tool its body: call the operation of the same name."""
        operation = function.__name__.removeprefix("bim_")
        if operation == "get_capabilities":
            operation = "capabilities"
        declared = signature(function)

        @wraps(function)
        async def call(*args: Any, **kwargs: Any) -> Any:
            bound = declared.bind(*args, **kwargs)
            bound.apply_defaults()
            return await run(operation, dict(bound.arguments))

        return call

    def tool(function: Any) -> Any:
        return mcp.tool()(forward(function))

    # -- Read ---------------------------------------------------------------

    @tool
    async def bim_get_capabilities(doc_name: str | None = None) -> dict[str, Any]:
        """Report FreeCAD and IfcOpenShell versions, window presets and IFC support.

        Units for all bim_ tools: millimetres and degrees; "3.2 m" also works.
        Plan points are [x, y] or a grid reference such as "B2". North is +Y.
        """

    @tool
    async def bim_get_structure(
        elements: bool = False, doc_name: str | None = None
    ) -> dict[str, Any]:
        """Show the building: project, site, building, levels and element counts.

        Start here in an existing document.

        Args:
            elements: Also list the id, name and IFC class of each element.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_get_element(id: str, doc_name: str | None = None) -> dict[str, Any]:
        """Read one element: size, position, openings, IFC data and revision.

        Args:
            id: Element id such as "Wall003", or its unique name.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_query(
        ifc_class: str | None = None,
        level: str | None = None,
        name_contains: str | None = None,
        where: list[Condition] | None = None,
        imported: bool = False,
        limit: int = 50,
        offset: int = 0,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Find elements by class, level, name or value.

        Args:
            ifc_class: For example IfcWall, IfcDoor, IfcSpace.
            level: Level id or name.
            name_contains: Part of the name.
            where: Conditions on result fields ("thickness") or on properties
                ("Pset_WallCommon.FireRating"); all must hold.
            imported: Search the imported IFC files instead.
            limit: Page size.
            offset: Number of elements to skip.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_get_selection(doc_name: str | None = None) -> dict[str, Any]:
        """Read which elements the user has selected in the FreeCAD window.

        Use it when the user says "this wall" or "the selected door".
        """

    @tool
    async def bim_get_quantities(
        level: str | None = None, doc_name: str | None = None
    ) -> dict[str, Any]:
        """Count elements and total their lengths, areas and volumes.

        Args:
            level: Only this level.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_update_bill_of_materials(
        prices: list[ItemPrice] | None = None,
        currency: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create the bill of materials as a spreadsheet, or update it.

        Materials by thickness, doors and windows by size, and furniture, for the
        house and each level. Costs and totals are formulas. An update keeps the
        prices, notes and cells of the user. Call it again after changing the
        building. Never invent prices: use those the user gives.

        Args:
            prices: Unit prices. item and size as in the result; without size the
                price goes to all sizes of the item. per is the unit it applies to.
            currency: Shown in the title, such as "EUR".
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_get_areas(doc_name: str | None = None) -> dict[str, Any]:
        """List net room areas and the gross floor area of each level."""

    @tool
    async def bim_check_layout(
        level: str | None = None, doc_name: str | None = None
    ) -> dict[str, Any]:
        """Check rooms for overlaps, missing doors and areas below their target.

        Args:
            level: Only this level.
            doc_name: Document. Defaults to the active one.
        """

    @mcp.tool()
    async def bim_get_plan_view(
        level: str | None = None,
        ids: bool = True,
        dpi: int = 100,
        doc_name: str | None = None,
    ) -> CallToolResult:
        """Draw a floor plan image of one level, with ids and room areas.

        Look at it after larger changes. Works without a FreeCAD window.

        Args:
            level: Level id or name. Optional when there is one level.
            ids: Write element ids in the plan.
            dpi: Resolution, 50 to 200.
            doc_name: Document. Defaults to the active one.
        """
        result = await run(
            "get_plan_view",
            {"level": level, "ids": ids, "dpi": dpi, "doc_name": doc_name},
        )
        data = result.pop("data")
        mime_type = f"image/{result['format']}"
        return CallToolResult(
            content=[
                ImageContent(type="image", data=data, mime_type=mime_type),
                TextContent(type="text", text=json.dumps(result)),
            ],
            structured_content=result,
        )

    # -- Project ------------------------------------------------------------

    @tool
    async def bim_create_project(
        name: str | None = None,
        site: str | None = None,
        building: str | None = None,
        levels: list[LevelSpec] | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create project, site, building and levels in an open document.

        Do this first in a new document (create_document makes one).

        Args:
            name: Project name.
            site: Site name.
            building: Building name.
            levels: From bottom to top. The default height is 3000 and each
                level starts on top of the one before.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_add_level(
        name: str | None = None,
        elevation: Length | None = None,
        height: Length = 3000,
        building: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Add a level, by default on top of the highest one."""

    @tool
    async def bim_update_level(
        id: str,
        name: str | None = None,
        elevation: Length | None = None,
        height: Length | None = None,
        resize_walls: bool = True,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Rename a level or change its elevation or height; its contents follow.

        Args:
            id: Level id or name.
            name: New name.
            elevation: New elevation.
            height: New storey height.
            resize_walls: Also resize walls that had the old storey height, and
                lift the roof on them.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_assign_to_level(
        ids: list[str],
        level: str,
        shift: bool = True,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Move elements to another level.

        Args:
            ids: Element ids.
            level: Target level.
            shift: Also move them up or down to the new level.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    # -- Layout and rooms ---------------------------------------------------

    @tool
    async def bim_create_layout(
        rooms: list[RoomSpec],
        doors: list[LayoutOpening] | None = None,
        windows: list[LayoutOpening] | None = None,
        level: str | None = None,
        outer_thickness: Length = 300,
        inner_thickness: Length = 120,
        height: Length | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a whole floor plan from rooms: walls, rooms, doors and windows.

        The best start for a new floor. Rooms that touch share one wall. Room
        sizes are measured to wall centre lines, so net areas are smaller.

        Example: rooms=[{"name": "Living", "origin": [0, 0], "size": [5000, 4000]},
        {"name": "Hall", "origin": [5000, 0], "size": [2000, 4000]}],
        doors=[{"between": ["Living", "Hall"]}, {"room": "Hall", "side": "south"}],
        windows=[{"room": "Living", "side": "south", "width": 1800}]

        Args:
            rooms: Rooms that do not overlap. target_area is in square metres.
            doors: between two rooms, or room for a door to the outside.
            windows: room, and side when more than one side is outside.
                position is the distance from the west or south end of that wall,
                inside the room, or "middle" (default).
            level: Level id or name. Optional when there is one level.
            outer_thickness: Thickness of outside walls.
            inner_thickness: Thickness of walls between rooms.
            height: Wall height. Defaults to the level height.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_update_room(
        id: str,
        side: Side,
        distance: Length,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Make a room larger or smaller by moving the wall on one side.

        Touching walls, openings and the neighbouring rooms follow.

        Args:
            id: Room id or name.
            side: Which side to move.
            distance: Positive makes the room larger, negative smaller.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_create_space(
        point: Point | None = None,
        outline: list[Point] | None = None,
        name: str | None = None,
        number: str | None = None,
        use: str | None = None,
        target_area: float | None = None,
        level: str | None = None,
        height: Length | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a room (IfcSpace) between existing walls.

        Args:
            point: Any point in the room. The room then follows its walls.
            outline: Fixed corner points instead of point.
            name: Room name.
            number: Room number.
            use: What the room is for.
            target_area: Wanted net area in square metres.
            level: Level id or name. Optional when there is one level.
            height: Defaults to the level height.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_update_space(
        id: str,
        name: str | None = None,
        number: str | None = None,
        use: str | None = None,
        target_area: float | None = None,
        height: Length | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Change a room's name, number, use, target area or height.

        To change its size use bim_update_room or move its walls.
        """

    @tool
    async def bim_create_grid(
        x_spacings: list[Length],
        y_spacings: list[Length],
        origin: Point | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create structural axes: 1, 2, 3 along X and A, B, C along Y.

        Afterwards "B2" can be used as a point in every tool.

        Args:
            x_spacings: Distances between the numbered axes.
            y_spacings: Distances between the lettered axes.
            origin: Position of A1. Defaults to [0, 0].
            name: Grid name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    # -- Walls and openings -------------------------------------------------

    @tool
    async def bim_create_walls(
        walls: list[WallSegment] | None = None,
        outline: list[Point] | None = None,
        path: list[Point] | None = None,
        thickness: Length = 200,
        height: Length | None = None,
        align: Align = "Center",
        level: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create straight walls. Walls that touch are joined cleanly.

        Pass exactly one of walls, outline or path. Each straight piece becomes
        its own wall.

        Args:
            walls: Separate walls, each with start and end.
            outline: Corner points of a closed shape.
            path: Points of an open chain of walls.
            thickness: Default thickness.
            height: Defaults to the level height.
            align: Which side of the line the body lies on, looking from start
                to end.
            level: Level id or name. Optional when there is one level.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_update_wall(
        id: str,
        start: Point | None = None,
        end: Point | None = None,
        length: Length | None = None,
        thickness: Length | None = None,
        height: Length | None = None,
        align: Align | None = None,
        name: str | None = None,
        move_connected: bool = True,
        expected_revision: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Change a wall in place. Its doors, windows and joints are kept.

        Args:
            id: Wall id or name.
            start: New start point.
            end: New end point.
            length: New length, measured from the start.
            thickness: New thickness.
            height: New height.
            align: Which side of the line the body lies on.
            name: New name.
            move_connected: Let touching walls follow.
            expected_revision: From bim_get_element. The change is refused if
                the wall was edited since.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_move_walls(
        ids: list[str],
        vector: Point,
        move_connected: bool = True,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Move walls in plan; touching walls stretch along and rooms follow.

        Args:
            ids: Wall ids.
            vector: [dx, dy].
            move_connected: Let touching walls follow.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_add_opening(
        wall: str,
        kind: Literal["door", "window", "opening"] = "window",
        offset: Length | None = None,
        center: Length | None = None,
        width: Length | None = None,
        height: Length | None = None,
        sill: Length | None = None,
        preset: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Add a door, a window or a plain opening to a wall.

        Args:
            wall: Wall id or name.
            kind: door, window or opening.
            offset: Distance from the wall start to the near edge.
            center: Distance to the middle instead, or "middle".
            width: Defaults to 900 for doors and 1200 for windows.
            height: Opening height.
            sill: Height of the bottom above the wall base.
            preset: FreeCAD window preset; bim_get_capabilities lists them.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_update_opening(
        id: str,
        offset: Length | None = None,
        center: Length | None = None,
        width: Length | None = None,
        height: Length | None = None,
        sill: Length | None = None,
        wall: str | None = None,
        name: str | None = None,
        expected_revision: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Resize a door or window, slide it along its wall or change its wall.

        Args:
            id: Door, window or opening id.
            offset: New distance from the wall start to the near edge.
            center: New distance to the middle, or "middle".
            width: New width, grown around the middle.
            height: New height.
            sill: New sill height.
            wall: Move it to this wall.
            name: New name.
            expected_revision: From bim_get_element.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    # -- Structure, roofs and stairs ----------------------------------------

    @tool
    async def bim_create_slab(
        outline: list[Point] | Literal["walls"] = "walls",
        holes: list[list[Point]] | None = None,
        thickness: Length = 200,
        top_offset: Length = 0,
        base_slab: bool = False,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a floor slab. Its top lies on the level.

        Args:
            outline: Corner points, or "walls" for the outside of the walls.
            holes: Outlines to cut out, for example for stairs.
            thickness: Slab thickness.
            top_offset: Height of the top above the level.
            base_slab: Mark it as a ground slab in IFC.
            level: Level id or name. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_create_column(
        points: list[Point],
        width: Length = 300,
        depth: Length | None = None,
        height: Length | None = None,
        rotation: float = 0,
        profile: str | None = None,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create columns centred on points, such as ["A1", "A2"].

        They are rectangular, or have a standard profile such as HEA200.
        """

    @tool
    async def bim_create_beam(
        start: Point,
        end: Point,
        width: Length = 200,
        height: Length = 300,
        top: Length | None = None,
        profile: str | None = None,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a beam with a rectangular section or a standard profile.

        Args:
            start: Start point.
            end: End point.
            width: Beam width.
            height: Beam depth.
            top: Top above the level. Defaults to the storey height.
            profile: Standard profile such as IPE200; replaces width and height.
            level: Level id or name. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_update_structure(
        id: str,
        profile: str | None = None,
        outline: list[Point] | Literal["walls"] | None = None,
        holes: list[list[Point]] | None = None,
        thickness: Length | None = None,
        top_offset: Length | None = None,
        start: Point | None = None,
        end: Point | None = None,
        top: Length | None = None,
        point: Point | None = None,
        width: Length | None = None,
        depth: Length | None = None,
        height: Length | None = None,
        rotation: float | None = None,
        name: str | None = None,
        expected_revision: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Change a slab, flat roof, column or beam in place.

        Slab and flat roof: outline, holes ([] removes them), thickness,
        top_offset. Column: point, width, depth, height, rotation. Beam: start,
        end, width, height, top.
        """

    @tool
    async def bim_create_roof(
        kind: Literal["gable", "hip", "shed", "flat"] = "gable",
        outline: list[Point] | Literal["walls"] = "walls",
        angle: float = 30,
        thickness: Length = 200,
        overhang: Length = 300,
        base: Length | None = None,
        ridge: Literal["x", "y"] | None = None,
        low_side: Side | None = None,
        fit_walls: bool = True,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a roof. To change its shape, delete it and create it again.

        Args:
            kind: gable and shed need a rectangular outline.
            outline: Corner points, or "walls" for the outside of the walls.
            angle: Slope in degrees.
            thickness: Roof thickness.
            overhang: Eaves overhang.
            base: Height above the level. Defaults to the storey height.
            ridge: Direction of a gable's ridge. Defaults to the long side.
            low_side: Low side of a shed roof.
            fit_walls: With outline "walls", raise the outer walls to the roof, so
                that gables are closed.
            level: The top storey. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_fit_walls_to_roof(
        roof: str,
        walls: list[str] | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Raise walls to the underside of a sloped roof, such as gable walls.

        The walls keep following the roof. To undo it for one wall, give it a height
        with bim_update_wall. bim_create_roof already does this for outer walls.

        Args:
            roof: Roof id or name.
            walls: Wall ids, also inner walls. Defaults to the outer walls below.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    # -- Pipes, equipment and advanced structure ------------------------------

    @tool
    async def bim_create_pipe(
        path: list[list[Length]],
        kind: Literal["pipe", "duct"] = "pipe",
        diameter: Length | None = None,
        width: Length | None = None,
        height: Length | None = None,
        wall_thickness: Length = 0,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a pipe or duct along a path, with a fitting at each bend.

        Args:
            path: Points [x, y, z] of the centre line; z is above the level.
            kind: pipe or duct.
            diameter: Outside diameter. Defaults to 50 for a pipe, 200 for a duct.
            width: Width of a rectangular duct, instead of diameter.
            height: Height of a rectangular duct.
            wall_thickness: 0 makes it solid.
            level: Level id or name. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_create_equipment(
        ifc_class: str,
        point: Point,
        size: list[Length],
        rotation: float = 0,
        base: Length = 0,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a device as a box with its real size and IFC class.

        Args:
            ifc_class: Such as IfcBoiler, IfcSanitaryTerminal or IfcSpaceHeater.
            point: Centre in plan.
            size: [width, depth, height].
            rotation: Degrees around the vertical axis.
            base: Height of its underside above the level.
            level: Level id or name. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_find_furniture(
        query: str = "",
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Search the FreeCAD parts library for furniture and appliances.

        Args:
            query: One or two English words, such as "fridge" or "double bed". Empty
                lists the folders.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_place_furniture(
        item: str,
        point: Point | None = None,
        room: str | None = None,
        side: Side | None = None,
        position: Length | Literal["middle"] = "middle",
        gap: Length = 0,
        rotation: float = 0,
        base: Length = 0,
        ifc_class: str | None = None,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Place an item of the parts library: with its back to a wall, or at a point.

        Its real size is in the result; dry_run shows it first. Look at the plan or
        a view afterwards: a few items face another way and need rotation.

        Args:
            item: From bim_find_furniture.
            point: Middle of the item in plan. Its front faces south at rotation 0.
            room: Room id or name, together with side.
            side: Side of the room behind the item.
            position: Free wall before the item, from the west or south end.
            gap: Distance to the wall.
            rotation: Degrees counter-clockwise, added to the direction from side.
            base: Height of its underside above the level.
            ifc_class: Instead of the class derived from the name.
            level: Level id or name. Defaults to the level of the room.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_create_curtain_wall(
        start: Point,
        end: Point,
        height: Length | None = None,
        base: Length = 0,
        panel_width: Length = 1200,
        panel_height: Length | None = None,
        mullion: Length = 50,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a glass wall with mullions. It does not join or bound rooms.

        Args:
            start: Start point.
            end: End point.
            height: Defaults to the storey height.
            base: Height of its underside above the level.
            panel_width: Largest width of a glass panel.
            panel_height: Largest height of a glass panel. Defaults to one row.
            mullion: Size of the square mullions.
            level: Level id or name. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_create_panel(
        outline: list[Point] | None = None,
        start: Point | None = None,
        end: Point | None = None,
        height: Length | None = None,
        thickness: Length = 18,
        base: Length = 0,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a thin plate: flat with outline, or standing with start and end.

        base is the height of its underside above the level.
        """

    @tool
    async def bim_create_truss(
        start: Point,
        end: Point,
        height: Length = 500,
        end_height: Length | None = None,
        base: Length | None = None,
        sections: int | None = None,
        member: Length = 60,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a truss with two chords and diagonal rods.

        Args:
            start: Start point.
            end: End point.
            height: Height at the start.
            end_height: Height at the end, for a sloped top. Defaults to height.
            base: Underside above the level. Defaults to the storey height.
            sections: Number of bays. Defaults to about one for each metre.
            member: Size of the square chords; the rods are half of it.
            level: Level id or name. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_create_frame(
        path: list[list[Length]],
        closed: bool = False,
        profile: str | None = None,
        width: Length = 100,
        height: Length | None = None,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a member along a path, such as a steel portal or an edge trim.

        Args:
            path: Points [x, y, z]; z is above the level.
            closed: Connect the last point to the first.
            profile: Standard profile such as IPE200, or use width and height.
            width: Width of a rectangular section.
            height: Height of a rectangular section. Defaults to width.
            level: Level id or name. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_create_rebar(
        host: str,
        kind: Literal["bars", "stirrups"] = "bars",
        face: Literal["bottom", "top"] = "bottom",
        amount: int | None = None,
        spacing: Length | None = None,
        diameter: Length = 12,
        cover: Length = 30,
        direction: Literal["x", "y"] = "x",
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Reinforce a rectangular beam, column or slab. It follows later changes.

        This only draws the bars; it does not calculate what is needed.

        Args:
            host: The beam, column or slab.
            kind: One row of straight bars, or stirrups around a beam or column.
            face: Side of the row of bars. For a column these are two opposite
                sides.
            amount: Number of bars. Pass amount or spacing.
            spacing: Largest distance between bars.
            diameter: Bar diameter.
            cover: Concrete cover.
            direction: Direction of the bars in a slab.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_create_stairs(
        start: Point,
        direction: float = 0,
        width: Length = 1000,
        length: Length | None = None,
        height: Length | None = None,
        steps: int | None = None,
        railings: bool = True,
        level: str | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a straight flight of stairs up from a level.

        The slab above needs a hole: see holes in bim_create_slab.

        Args:
            start: Bottom corner that is on the left when going up.
            direction: Angle of going up: 0 is east, 90 is north.
            width: Flight width.
            length: Length in plan. Defaults to 280 for each tread.
            height: Defaults to the storey height.
            steps: Number of risers. Defaults to risers of at most 180.
            railings: Add railings on both sides.
            level: Level id or name. Optional when there is one level.
            name: Name.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    # -- Any element --------------------------------------------------------

    @tool
    async def bim_move(
        ids: list[str],
        vector: Point,
        dz: Length = 0,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Move elements by [dx, dy] and dz.

        For walls prefer bim_move_walls, which takes connected walls along.
        """

    @tool
    async def bim_copy(
        ids: list[str] | None = None,
        vector: Point | None = None,
        to_level: str | None = None,
        from_level: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Copy elements by a vector or to another level.

        Args:
            ids: Elements to copy; walls bring their doors and windows.
            vector: [dx, dy].
            to_level: Put the copies on this level at the same plan position.
            from_level: Copy everything on this level instead of ids.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_delete(
        ids: list[str],
        with_contents: bool = False,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Delete elements with their openings and helper geometry.

        Args:
            ids: Element or level ids.
            with_contents: Needed to delete a level that is not empty.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    # -- Data ---------------------------------------------------------------

    @tool
    async def bim_set_properties(
        ids: list[str],
        property_sets: dict[str, dict[str, Any]],
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Set IFC property set values.

        Example: {"Pset_WallCommon": {"FireRating": "EI60", "IsExternal": true}}

        Args:
            ids: Element ids.
            property_sets: Values by set and property. null removes a property.
                {"type": "IfcThermalTransmittanceMeasure", "value": 0.2} sets
                the type; normally it is chosen for you.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_set_ifc_class(
        ids: list[str],
        ifc_class: str | None = None,
        predefined_type: str | None = None,
        classification: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Change the IFC class, predefined type or classification code.

        Args:
            ids: Element ids.
            ifc_class: For example IfcCovering.
            predefined_type: For example FLOORING.
            classification: Code such as "Ss_25_10".
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_set_material(
        ids: list[str],
        material: str | None = None,
        color: str | None = None,
        layers: list[MaterialLayer] | None = None,
        name: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Assign one material, or layers to walls.

        Args:
            ids: Element ids.
            material: Material name. It is created when it does not exist.
            color: "#rrggbb" for a new material.
            layers: Wall layers from outside to inside, instead of material.
                The wall thickness becomes their sum.
            name: Name of the layer set.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_set_object_properties(
        id: str,
        values: dict[str, Any],
        expected_revision: str | None = None,
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Set plain FreeCAD properties for which there is no other bim_ tool.

        Args:
            id: Element id.
            values: FreeCAD property names with values, for example
                {"Description": "Load bearing"}.
            expected_revision: From bim_get_element.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @tool
    async def bim_apply_changes(
        changes: list[Change],
        dry_run: bool = False,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Run several bim_ changes as one undo step: all of them or none.

        Example: [{"operation": "create_walls", "args": {"path": [[0, 0], [4000,
        0]]}}, {"operation": "add_opening", "args": {"wall": "$0.walls.0.id",
        "kind": "door", "center": "middle"}}]

        Args:
            changes: operation is a bim_ tool name and args are its arguments.
                "$0.walls.0.id" takes a value from the result of change 0.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    # -- IFC files ----------------------------------------------------------

    @file_tool(mcp, get_bridge=get_bridge)
    @forward
    async def bim_export_ifc(
        file_path: str,
        schema: Literal["IFC4", "IFC2X3"] = "IFC4",
        levels: list[str] | None = None,
        doc_name: str | None = None,
    ) -> dict[str, Any]:
        """Export the building to an IFC file, read it back and check it.

        Element GlobalIds stay the same in every export. The result lists
        missing elements and schema errors.

        Args:
            file_path: Absolute path that ends with .ifc, on FreeCAD's computer.
            schema: IFC4, or IFC2X3 for older programs.
            levels: Export only these levels.
            doc_name: Document. Defaults to the active one.
        """

    @file_tool(mcp)
    @forward
    async def bim_import_ifc(
        file_path: str, dry_run: bool = False, doc_name: str | None = None
    ) -> dict[str, Any]:
        """Add an existing IFC file to the open document, to look at or build on.

        Its elements become fixed shapes with their IFC data. Read them with
        bim_query(imported=true) and bim_get_element; they cannot be changed and
        are not part of bim_export_ifc. bim_delete removes the whole import.

        Args:
            file_path: Absolute path on FreeCAD's computer.
            dry_run: Report the effect and undo it.
            doc_name: Document. Defaults to the active one.
        """

    @file_tool(mcp, read_only=True)
    @forward
    async def bim_validate_ifc(file_path: str, strict: bool = False) -> dict[str, Any]:
        """Check an IFC file against its schema and count its elements.

        Args:
            file_path: Absolute path on FreeCAD's computer.
            strict: Also check the rules of the IFC standard. Slower; use it
                before handing a file over.
        """
