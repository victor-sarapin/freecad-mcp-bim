"""Live tests for the BIM tools against the running FreeCAD.

Every test builds its own small building with the MCP tools and compares the
result with numbers worked out by hand: volumes, areas and positions.
"""

import base64
import math
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from freecad_mcp.bridge.xmlrpc import XmlRpcBridge
from freecad_mcp.config import get_config
from freecad_mcp.tools.bim import register_bim_tools
from freecad_mcp.tools.view import register_view_tools
from tests.integration.auth_support import integration_credentials

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

Tools = dict[str, Callable[..., Awaitable[Any]]]

HOUSE = [[0, 0], [8000, 0], [8000, 6000], [0, 6000]]
ROOMS = [
    {"name": "Living", "origin": [0, 0], "size": [6000, 5000], "target_area": 25},
    {"name": "Kitchen", "origin": [6000, 0], "size": [4000, 3000]},
    {"name": "Bath", "origin": [6000, 3000], "size": [2000, 2000]},
    {"name": "Hall", "origin": [8000, 3000], "size": [2000, 2000]},
    {"name": "Bedroom", "origin": [0, 5000], "size": [10000, 4000]},
]
DOORS = [
    {"between": ["Hall", "outside"], "width": 1000},
    {"between": ["Living", "Kitchen"]},
    {"between": ["Kitchen", "Hall"]},
    {"between": ["Bath", "Hall"], "width": 800},
    {"between": ["Hall", "Bedroom"]},
]
WINDOWS = [
    {"room": "Living", "side": "south", "width": 2000},
    {"room": "Kitchen", "side": "south"},
    {"room": "Bedroom", "side": "north", "position": 1000},
]


@pytest.fixture
async def bridge() -> AsyncIterator[XmlRpcBridge]:
    """A connected XML-RPC bridge."""
    config = get_config()
    b = XmlRpcBridge(
        host=config.socket_host,
        port=config.xmlrpc_port,
        **integration_credentials(),
    )
    await b.connect()
    try:
        yield b
    finally:
        await b.disconnect()


@pytest.fixture
async def tools(bridge: XmlRpcBridge, monkeypatch: pytest.MonkeyPatch) -> Tools:
    """The BIM and view tools, without the interactive file review."""
    monkeypatch.setenv("FREECAD_ALLOW_UNREVIEWED_FILE_OPERATIONS", "true")
    mcp = MagicMock()
    result: Tools = {}

    def tool_decorator(**_kwargs: Any) -> Callable[[Any], Any]:
        return lambda func: result.setdefault(func.__name__, func)

    mcp.tool = tool_decorator

    async def get_bridge() -> XmlRpcBridge:
        return bridge

    register_bim_tools(mcp, get_bridge)
    register_view_tools(mcp, get_bridge)
    return result


Run = Callable[..., Awaitable[Any]]


@pytest.fixture
async def run(bridge: XmlRpcBridge) -> Run:
    """Evaluate an expression in FreeCAD; ``doc`` is the active document."""

    async def evaluate(expression: str) -> Any:
        result = await bridge.execute_python(
            f"doc = FreeCAD.ActiveDocument\n_result_ = {expression}\n"
        )
        assert result.success, result.error_traceback
        return result.result

    return evaluate


@pytest.fixture
async def house(bridge: XmlRpcBridge, tools: Tools) -> AsyncIterator[dict[str, Any]]:
    """A document with two levels (2.8 m and 3 m) and no elements."""
    name = f"McpBim_{uuid4().hex[:12]}"
    result = await bridge.execute_python(
        f"_result_ = FreeCAD.newDocument({name!r}).Name"
    )
    assert result.success, result.error_traceback
    project = await tools["bim_create_project"](
        name="Test house",
        levels=[{"name": "GF", "height": "2.8 m"}, {"name": "1F", "height": 3000}],
    )
    ground, first = (level["id"] for level in project["levels"])
    try:
        yield {"doc": name, "ground": ground, "first": first}
    finally:
        await bridge.execute_python(
            f"for n in list(FreeCAD.listDocuments()):\n"
            f"    if n == {name!r}: FreeCAD.closeDocument(n)\n"
        )


def _volume(name: str) -> str:
    return f"doc.getObject({name!r}).Shape.Volume / 1e9"


async def _walls(tools: Tools, house: dict[str, Any], **kwargs: Any) -> list[str]:
    result = await tools["bim_create_walls"](level=house["ground"], **kwargs)
    return [wall["id"] for wall in result["walls"]]


async def _fused(run: Run, walls: list[str]) -> tuple[float, float]:
    """Sum of the wall volumes, and the volume of their union."""
    shapes = f"[doc.getObject(n).Shape for n in {walls!r}]"
    total = await run(f"sum(s.Volume for s in {shapes}) / 1e9")
    union = await run(f"(lambda s: s[0].multiFuse(s[1:]).Volume / 1e9)({shapes})")
    return total, union


async def test_capabilities(tools: Tools) -> None:
    """Versions, presets and IFC support are reported without a document too."""
    info = await tools["bim_get_capabilities"]()
    assert info["api_version"] == 1
    assert "Simple door" in info["window_presets"]
    assert info["ifc_export"] is True


async def test_walls_meet_without_overlap(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Joined walls neither overlap nor leave gaps, also after a T-joint."""
    walls = await _walls(tools, house, outline=HOUSE, thickness=300)
    total, union = await _fused(run, walls)
    assert total == pytest.approx((8.3 * 6.3 - 7.7 * 5.7) * 2.8)
    assert union == pytest.approx(total)
    walls += await _walls(
        tools,
        house,
        walls=[{"start": [5000, 0], "end": [5000, 6000], "thickness": 120}],
    )
    assert await run(_volume(walls[-1])) == pytest.approx(0.12 * 5.7 * 2.8)
    with pytest.raises(ToolError, match="on top of"):
        await _walls(tools, house, walls=[{"start": [1000, 0], "end": [3000, 0]}])


async def test_awkward_walls(tools: Tools, house: dict[str, Any]) -> None:
    """Crossing walls are reported; impossible ones are refused."""
    cross = [
        {"start": [0, 0], "end": [6000, 0]},
        {"start": [3000, -3000], "end": [3000, 3000]},
    ]
    result = await tools["bim_create_walls"](level=house["ground"], walls=cross)
    assert "cross" in result["warnings"][0]
    for bad in ({"end": [9000, 9000]}, {"end": [9000, 9500], "thickness": 0}):
        with pytest.raises(ToolError, match="at least"):
            await _walls(tools, house, walls=[{"start": [9000, 9000], **bad}])


async def test_hip_roof_on_an_l_shape(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """The roof faces cover the whole plan without holes or overlaps."""
    outline = [[0, 0], [12, 0], [12, 6], [5, 6], [5, 11], [0, 11]]
    roof = await tools["bim_create_roof"](
        level=house["ground"],
        kind="hip",
        outline=[[x * 1000, y * 1000] for x, y in outline],
        overhang=0,
    )
    expected = (12 * 6 + 5 * 5) * 0.2 / math.cos(math.radians(30))
    assert await run(_volume(roof["roof"]["id"])) == pytest.approx(expected)


async def test_twenty_edits_undo_and_redo_exactly(
    tools: Tools, house: dict[str, Any]
) -> None:
    """A long session in one document returns to every earlier state."""
    await tools["bim_create_layout"](
        level=house["ground"],
        rooms=ROOMS[:2],
        doors=DOORS[1:2],
        windows=WINDOWS[:2],
    )

    async def state() -> Any:
        elements = (await tools["bim_query"](limit=500))["elements"]
        return elements, (await tools["bim_get_quantities"]())["rows"]

    states = [await state()]
    for i in range(20):
        if i % 2:
            await tools["bim_update_wall"](id="Wall 01", thickness=250 + i)
        else:
            distance = 50 if i % 4 else -50
            await tools["bim_update_room"](id="Living", side="east", distance=distance)
        states.append(await state())
    for expected in reversed(states[:-1]):
        await tools["undo"]()
        assert await state() == expected
    for expected in states[1:]:
        await tools["redo"]()
        assert await state() == expected


async def test_doors_and_windows_cut_their_wall(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Openings remove exactly their own volume and stay in the wall."""
    walls = await _walls(tools, house, outline=HOUSE, thickness=300)
    before = await run(_volume(walls[1]))
    window = await tools["bim_add_opening"](
        wall=walls[1], kind="window", center="middle", width=1500, height=1200
    )
    assert await run(_volume(walls[1])) == pytest.approx(before - 0.3 * 1.5 * 1.2)
    window_id = window["opening"]["id"]
    with pytest.raises(ToolError):
        await tools["bim_add_opening"](wall=walls[1], center="middle")
    with pytest.raises(ToolError):
        await tools["bim_add_opening"](wall=walls[1], offset=5500)

    changed = await tools["bim_update_opening"](id=window_id, offset=600, width=1000)
    assert changed["opening"]["offset"] == pytest.approx(600)
    assert await run(_volume(walls[1])) == pytest.approx(before - 0.3 * 1.0 * 1.2)

    # To another wall: the old one closes again.
    other = await run(_volume(walls[2]))
    moved = await tools["bim_update_opening"](id=window_id, wall=walls[2])
    assert moved["opening"]["wall"] == walls[2]
    assert await run(_volume(walls[1])) == pytest.approx(before)
    assert await run(_volume(walls[2])) == pytest.approx(other - 0.3 * 1.0 * 1.2)

    deleted = await tools["bim_delete"](ids=[window_id])
    assert window_id in deleted["changes"]["deleted"]
    assert await run(_volume(walls[2])) == pytest.approx(other)


async def test_layout_and_room_changes(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """A plan from rooms shares walls, and moving one wall changes both rooms."""
    plan = await tools["bim_create_layout"](
        level=house["ground"], rooms=ROOMS, doors=DOORS, windows=WINDOWS
    )
    walls = [w["id"] for w in plan["walls"]]
    assert {w["thickness"] for w in plan["walls"]} == {300, 120}
    total, union = await _fused(run, walls)
    assert union == pytest.approx(total)
    rooms = {r["name"]: r for r in plan["rooms"]}
    assert rooms["Living"]["area_m2"] == pytest.approx(5.79 * 4.79, abs=0.02)
    check = await tools["bim_check_layout"]()
    assert check["problems"] == []

    changed = await tools["bim_update_room"](
        id=rooms["Living"]["id"], side="east", distance=-400
    )
    ids = {item["id"] for item in changed["changes"]["changed"]}
    assert {rooms["Living"]["id"], rooms["Kitchen"]["id"], rooms["Bath"]["id"]} <= ids
    living = await tools["bim_get_element"](id="Living")
    assert living["area_m2"] == pytest.approx(5.39 * 4.79, abs=0.02)
    total, union = await _fused(run, walls)
    assert union == pytest.approx(total)

    await tools["undo"]()
    living = await tools["bim_get_element"](id="Living")
    assert living["area_m2"] == pytest.approx(5.79 * 4.79, abs=0.02)
    await tools["redo"]()
    living = await tools["bim_get_element"](id="Living")
    assert living["area_m2"] == pytest.approx(5.39 * 4.79, abs=0.02)


async def test_moving_a_wall_keeps_the_rest(
    tools: Tools, house: dict[str, Any]
) -> None:
    """Connected walls stretch; ids, openings and unrelated walls stay."""
    walls = await _walls(tools, house, outline=HOUSE)
    window = await tools["bim_add_opening"](wall=walls[1], center="middle")
    untouched = await tools["bim_get_element"](id=walls[3])
    result = await tools["bim_move_walls"](ids=[walls[1]], vector=[1000, 0])
    assert walls[3] not in {item["id"] for item in result["changes"]["changed"]}
    assert result["changes"]["created"] == []
    assert result["changes"]["deleted"] == []
    south = await tools["bim_get_element"](id=walls[0])
    assert south["length"] == pytest.approx(9000)
    kept = await tools["bim_get_element"](id=window["opening"]["id"])
    assert kept["wall"] == walls[1]
    assert (await tools["bim_get_element"](id=walls[3])) == untouched


async def test_structure_roof_and_stairs(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Slabs, columns, beams, roofs and stairs have the asked sizes."""
    level = house["ground"]
    walls = await _walls(tools, house, outline=HOUSE, thickness=300)
    slab = await tools["bim_create_slab"](
        level=level, outline=HOUSE, holes=[[[1000, 1000], [4000, 1000], [4000, 2000]]]
    )
    slab_id = slab["slab"]["id"]
    assert await run(_volume(slab_id)) == pytest.approx((48 - 1.5) * 0.2)
    await tools["bim_update_structure"](id=slab_id, holes=[], thickness=250)
    assert await run(_volume(slab_id)) == pytest.approx(48 * 0.25)
    with pytest.raises(ToolError, match="has no"):
        await tools["bim_update_structure"](id=slab_id, rotation=10)

    await tools["bim_create_grid"](x_spacings=[4000, 4000], y_spacings=[3000])
    columns = await tools["bim_create_column"](level=level, points=["B2", "A1"])
    assert columns["columns"][0]["point"][:2] == pytest.approx([4000, 3000])
    beam = await tools["bim_create_beam"](level=level, start="B1", end="B3")
    assert await run(_volume(beam["beam"]["id"])) == pytest.approx(8 * 0.2 * 0.3)

    for kind in ("gable", "hip", "shed", "flat"):
        roof = await tools["bim_create_roof"](level=level, kind=kind, dry_run=True)
        assert roof["dry_run"]
    roof = await tools["bim_create_roof"](level=level, kind="gable", angle=45)
    top = await run(f"doc.getObject({roof['roof']['id']!r}).Shape.BoundBox.ZMax")
    assert top > 2800 + 6300 / 2

    stairs = await tools["bim_create_stairs"](level=level, start=[1000, 1000])
    assert stairs["stairs"]["steps"] == 16
    assert len(walls) == 4


async def test_levels_carry_their_contents(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Copying a storey and moving a level keep walls and windows together."""
    walls = await _walls(tools, house, outline=HOUSE)
    await tools["bim_add_opening"](wall=walls[0], center="middle", sill=900)
    copied = await tools["bim_copy"](from_level=house["ground"], to_level="1F")
    assert len(copied["changes"]["created"]) == 5
    assert {c["height"] for c in copied["copies"]} == {3000}
    await tools["bim_update_level"](id="1F", elevation=3200, name="First")
    lows = await run(
        "sorted({round(o.Shape.BoundBox.ZMin) for o in doc.Objects "
        "if getattr(o, 'IfcType', '') in ('Wall', 'Window')})"
    )
    assert lows == [0, 900, 3200, 4100]
    single = await tools["bim_get_element"](id=walls[2])
    await tools["bim_assign_to_level"](ids=[walls[2]], level="First")
    assert single["level"] != (await tools["bim_get_element"](id=walls[2]))["level"]


async def test_selection_and_silent_changes(
    tools: Tools, house: dict[str, Any], bridge: XmlRpcBridge
) -> None:
    """The user's selection is readable, and a change without effect says so."""
    walls = await _walls(tools, house, outline=HOUSE)
    same = await tools["bim_update_wall"](id=walls[1])
    assert "Nothing changed" in same["warnings"][-1]
    if not (await tools["bim_get_capabilities"]())["gui"]:
        with pytest.raises(ToolError, match="needs the FreeCAD window"):
            await tools["bim_get_selection"]()
        return
    result = await bridge.execute_python(
        "import FreeCADGui\nFreeCADGui.Selection.clearSelection()\n"
        f"FreeCADGui.Selection.addSelection({house['doc']!r}, {walls[2]!r}, 'Face1')"
    )
    assert result.success, result.error_traceback
    selected = await tools["bim_get_selection"]()
    assert [(e["id"], e["picked"]) for e in selected["elements"]] == [
        (walls[2], ["Face1"])
    ]


async def test_batch_is_all_or_nothing(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """A failing batch leaves no trace and a good one is a single undo step."""
    count = await run("len(doc.Objects)")
    wall = {
        "operation": "create_walls",
        "args": {"level": house["ground"], "path": [[0, 0], [5000, 0]]},
    }
    door = {"operation": "bim_add_opening", "args": {"wall": "$0.walls.0.id"}}
    bad = {**door, "args": {**door["args"], "offset": 99999}}
    with pytest.raises(ToolError, match=r"changes\[1\]"):
        await tools["bim_apply_changes"](changes=[wall, bad])
    typo = {**door, "args": {**door["args"], "centre": "middle"}}
    with pytest.raises(ToolError, match="has no argument centre"):
        await tools["bim_apply_changes"](changes=[wall, typo])
    assert await run("len(doc.Objects)") == count

    good = {**door, "args": {**door["args"], "center": "middle", "kind": "door"}}
    await tools["bim_apply_changes"](changes=[wall, good])
    assert await run("len(doc.Objects)") > count
    await tools["undo"]()
    assert await run("len(doc.Objects)") == count


async def test_user_edits_are_respected(
    tools: Tools, house: dict[str, Any], bridge: XmlRpcBridge
) -> None:
    """A stale revision is refused and a hand-made edit is read back."""
    walls = await _walls(tools, house, path=[[0, 0], [5000, 0]])
    revision = (await tools["bim_get_element"](id=walls[0]))["revision"]
    edit = await bridge.execute_python(
        f"w = FreeCAD.ActiveDocument.getObject({walls[0]!r})\n"
        "w.Base.End = w.Base.End + FreeCAD.Vector(-500, 0, 0)\n"
        "FreeCAD.ActiveDocument.recompute()\n"
    )
    assert edit.success, edit.error_traceback
    with pytest.raises(ToolError):
        await tools["bim_update_wall"](
            id=walls[0], thickness=250, expected_revision=revision
        )
    await tools["bim_update_wall"](id=walls[0], thickness=250)
    wall = await tools["bim_get_element"](id=walls[0])
    assert wall["length"] == pytest.approx(4500)
    assert wall["thickness"] == pytest.approx(250)


async def test_data_query_and_quantities(tools: Tools, house: dict[str, Any]) -> None:
    """Property sets, classes, layers, queries and totals agree."""
    walls = await _walls(tools, house, outline=HOUSE, thickness=300)
    sets = {"Pset_WallCommon": {"FireRating": "EI60", "IsExternal": True}}
    await tools["bim_set_properties"](ids=walls[:2], property_sets=sets)
    found = await tools["bim_query"](
        where=[
            {"field": "Pset_WallCommon.FireRating", "value": "EI60"},
            {"field": "length", "op": ">", "value": "7 m"},
        ]
    )
    assert [e["id"] for e in found["elements"]] == [walls[0]]
    await tools["bim_set_material"](
        ids=[walls[0]],
        layers=[
            {"material": "Brick", "thickness": 120},
            {"material": "Wool", "thickness": 150},
        ],
    )
    assert (await tools["bim_get_element"](id=walls[0]))["thickness"] == 270
    await tools["bim_set_object_properties"](
        id=walls[0], values={"Description": "Load bearing"}
    )
    await tools["bim_set_ifc_class"](ids=[walls[3]], ifc_class="IfcCovering")
    changed = await tools["bim_get_element"](id=walls[3])
    assert changed["ifc_class"] == "IfcCovering"
    rows = (await tools["bim_get_quantities"]())["rows"]
    assert {r["ifc_class"]: r["count"] for r in rows} == {
        "IfcWall": 3,
        "IfcCovering": 1,
    }


async def test_plan_view_is_an_image(tools: Tools, house: dict[str, Any]) -> None:
    """The plan image needs no FreeCAD window."""
    await _walls(tools, house, outline=HOUSE)
    result = await tools["bim_get_plan_view"](level=house["ground"])
    data = base64.b64decode(result.content[0].data)
    assert data.startswith(b"\x89PNG")
    assert len(data) > 5000


@pytest.mark.parametrize("schema", ["IFC4", "IFC2X3"])
async def test_ifc_export(
    tools: Tools, house: dict[str, Any], run: Run, tmp_path: Path, schema: str
) -> None:
    """The file is complete, valid and keeps its GlobalIds."""
    level = house["ground"]
    await tools["bim_create_layout"](
        level=level, rooms=ROOMS, doors=DOORS, windows=WINDOWS
    )
    await tools["bim_add_opening"](
        wall="Wall 01", kind="opening", offset=300, width=500
    )
    await tools["bim_create_slab"](level=level)
    await tools["bim_create_stairs"](level=level, start=[500, 1200])
    await tools["bim_create_roof"](level=level, kind="hip")
    sets = {"Pset_WallCommon": {"FireRating": "EI60"}}
    await tools["bim_set_properties"](ids=["Wall 01"], property_sets=sets)

    guids = []
    for name in ("first.ifc", "second.ifc"):
        path = tmp_path / name
        result = await tools["bim_export_ifc"](file_path=str(path), schema=schema)
        assert result["complete"], result
        assert result["valid"], result
        assert result["exported"]["IfcDoor"] == 5
        assert result["exported"]["IfcSpace"] == 5
        guids.append(
            await run(
                "(lambda m: sorted(p.GlobalId for p in m.by_type('IfcProduct') "
                "+ m.by_type('IfcProject')))"
                f"(__import__('ifcopenshell').open({str(path)!r}))"
            )
        )
        await tools["bim_update_room"](id="Living", side="east", distance=-100)
    assert guids[0] == guids[1]
    links = await run(
        "len(__import__('ifcopenshell').open("
        f"{str(path)!r}).by_type('IfcRelFillsElement'))"
    )
    assert links == 8
    checked = await tools["bim_validate_ifc"](file_path=str(tmp_path / "second.ifc"))
    assert checked["valid"]
    ratings = await run(
        "(lambda m, u: [u.get_psets(w).get('Pset_WallCommon', {}).get('FireRating') "
        "for w in m.by_type('IfcWall')])(__import__('ifcopenshell').open("
        f"{str(path)!r}), __import__('ifcopenshell.util.element', fromlist=['x']))"
    )
    assert ratings.count("EI60") == 1


async def test_save_and_reopen(
    tools: Tools, house: dict[str, Any], bridge: XmlRpcBridge, tmp_path: Path
) -> None:
    """A saved building can be edited further after opening it again."""
    walls = await _walls(tools, house, outline=HOUSE)
    room = await tools["bim_create_space"](level=house["ground"], point=[4000, 3000])
    area = room["space"]["area_m2"]
    assert area == pytest.approx(7.8 * 5.8, abs=0.01)
    path = tmp_path / "house.FCStd"
    result = await bridge.execute_python(
        f"d = FreeCAD.ActiveDocument\nd.saveAs({str(path)!r})\n"
        "FreeCAD.closeDocument(d.Name)\n"
        f"_result_ = FreeCAD.openDocument({str(path)!r}).Name"
    )
    assert result.success, result.error_traceback
    try:
        await tools["bim_move_walls"](ids=[walls[1]], vector=[1000, 0])
        areas = await tools["bim_get_element"](id=room["space"]["id"])
        assert areas["area_m2"] == pytest.approx(8.8 * 5.8, abs=0.01)
        assert math.isclose(areas["area_m2"] - area, 5.8, abs_tol=0.01)
    finally:
        await bridge.execute_python(f"FreeCAD.closeDocument({result.result!r})")


async def test_delete_accepts_parts_listed_with_their_element(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Listing a roof's outline or a stair's railing wires is not an error."""
    level = house["ground"]
    await _walls(tools, house, outline=HOUSE)
    before = await run(
        "_result_ = sorted(o.Name for o in FreeCAD.ActiveDocument.Objects)"
    )
    roof = await tools["bim_create_roof"](level=level, kind="gable")
    await tools["bim_create_stairs"](level=level, start=[1000, 1000])
    after = await run(
        "_result_ = sorted(o.Name for o in FreeCAD.ActiveDocument.Objects)"
    )
    added = [name for name in after if name not in before]
    outline = await run(
        f"_result_ = FreeCAD.ActiveDocument.getObject({roof['roof']['id']!r}).Base.Name"
    )
    with pytest.raises(ToolError, match="is part of"):
        await tools["bim_delete"](ids=[outline])
    await tools["bim_delete"](ids=added)
    left = await run(
        "_result_ = sorted(o.Name for o in FreeCAD.ActiveDocument.Objects)"
    )
    assert left == before
