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
    version = (await tools["bim_get_capabilities"]())["freecad_version"]
    if int(version.split(".")[0]) < 26:
        pytest.skip(f"The BIM tools need FreeCAD 26.3; this is {version}")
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


async def test_walls_end_at_a_gable_roof(
    tools: Tools, house: dict[str, Any], run: Run, tmp_path: Path
) -> None:
    """Gables are closed, follow the roof, and keep their shape in IFC."""
    walls = await _walls(
        tools,
        house,
        outline=[[0, 0], [8000, 0], [8000, 6000], [0, 6000]],
        thickness=200,
    )
    inner = (
        await _walls(
            tools,
            house,
            walls=[{"start": [4000, 0], "end": [4000, 6000], "thickness": 200}],
        )
    )[0]
    plain = [await run(_volume(w)) for w in walls]
    made = await tools["bim_create_roof"](
        kind="gable", angle=45, ridge="x", level=house["ground"]
    )
    roof = made["roof"]["id"]
    assert sorted(made["fitted_walls"]) == sorted(walls)
    # The underside starts at the outer top edge of the eaves walls.
    details = [(await tools["bim_get_element"](id=w)) for w in walls]
    assert "ends_at_roof" not in str(await tools["bim_get_element"](id=inner))
    assert all("ends_at_roof" in str(d) for d in details)
    raised = [await run(_volume(w)) for w in walls]
    # Whole gables add a triangle of 6200 x 3100, eaves walls a wedge. Corner
    # pieces belong to one of the two walls, so only the total is exact.
    solid = (6200 * 3100 / 2) * 200 * 2 + 200 * 200 / 2 * 7800 * 2
    assert sum(raised) - sum(plain) == pytest.approx(solid / 1e9, rel=0.01)
    overlap = await run(
        f"doc.getObject({walls[1]!r}).Shape.common(doc.getObject({roof!r}).Shape).Volume"
    )
    assert overlap < 1000

    with pytest.raises(ToolError, match="reaches into"):
        await tools["bim_add_opening"](
            wall=walls[1], kind="window", center=700, width=1000, height=1500, sill=2500
        )
    window = await tools["bim_add_opening"](
        wall=walls[1], kind="window", center=3000, width=1000, height=1200, sill=3200
    )
    assert not window["warnings"]

    fitted = await tools["bim_fit_walls_to_roof"](roof=roof, walls=[inner])
    assert fitted["walls"][0]["height"] == pytest.approx(5900, abs=1)

    path = str(tmp_path / "gable.ifc")
    report = await tools["bim_export_ifc"](file_path=path)
    assert report["complete"] and report["valid"], report
    sizes = await run(f"[doc.getObject(n).Shape.Volume/1e9 for n in {walls!r}]")
    import ifcopenshell.geom
    import ifcopenshell.util.shape

    model: Any = ifcopenshell.open(path)
    settings = ifcopenshell.geom.settings()
    create: Any = ifcopenshell.geom.create_shape
    exported = sorted(
        ifcopenshell.util.shape.get_volume(create(settings, w).geometry)
        for w in model.by_type("IfcWall")
        if w.Name != "Wall 05"
    )
    assert exported == pytest.approx(sorted(sizes), rel=1e-3)

    # A higher roof takes the walls along; a wall that leaves it is released.
    await tools["bim_move"](ids=[roof], vector=[0, 0], dz=300)
    data = str(await tools["bim_get_element"](id=inner))
    assert "'height': 6200" in data
    moved = await tools["bim_move_walls"](ids=[walls[1]], vector=[3000, 0])
    assert "no longer completely under" in " ".join(moved["warnings"])
    await tools["bim_delete"](ids=[roof])
    for wall in (*walls, inner):
        data = str(await tools["bim_get_element"](id=wall))
        assert "'height': 2800" in data and "ends_at_roof" not in data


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
    wall: dict[str, Any] = {
        "operation": "create_walls",
        "args": {"level": house["ground"], "path": [[0, 0], [5000, 0]]},
    }
    door: dict[str, Any] = {
        "operation": "bim_add_opening",
        "args": {"wall": "$0.walls.0.id"},
    }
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
    outline = await run(f"doc.getObject({roof['roof']['id']!r}).Base.Name")
    with pytest.raises(ToolError, match="is part of"):
        await tools["bim_delete"](ids=[outline])
    await tools["bim_delete"](ids=added)
    left = await run(
        "_result_ = sorted(o.Name for o in FreeCAD.ActiveDocument.Objects)"
    )
    assert left == before


async def test_change_reports_old_and_new_values(
    tools: Tools, house: dict[str, Any]
) -> None:
    """A report shows what was asked for, what followed, and the values."""
    await tools["bim_create_layout"](
        level=house["ground"], rooms=ROOMS[:2], doors=DOORS[1:2], windows=WINDOWS[:2]
    )
    result = await tools["bim_update_room"](id="Living", side="north", distance=500)
    changed = {c["name"]: c for c in result["changes"]["changed"]}
    living = changed["Living"]
    assert "indirect" not in living
    assert living["now"]["area_m2"] - living["was"]["area_m2"] == pytest.approx(
        2.9, abs=0.2
    )
    assert all(c["indirect"] for name, c in changed.items() if name != "Living")
    walls = [c for c in changed.values() if "length" in c.get("now", {})]
    assert walls
    assert all(w["now"]["length"] - w["was"]["length"] == 500 for w in walls)


async def test_strict_ifc_check(
    tools: Tools, house: dict[str, Any], tmp_path: Path
) -> None:
    """The strict check passes our export and finds a broken rule."""
    await _walls(tools, house, outline=HOUSE)
    path = tmp_path / "house.ifc"
    await tools["bim_export_ifc"](file_path=str(path))
    good = await tools["bim_validate_ifc"](file_path=str(path), strict=True)
    assert good["valid"], good["schema_errors"]
    assert good["checked"] == "schema and rules"
    # IfcProject must have a name; the plain schema check cannot see that.
    text = path.read_text()
    line = next(x for x in text.splitlines() if "=IFCPROJECT(" in x)
    parts = line.split(",")
    parts[2] = "$"
    path.write_text(text.replace(line, ",".join(parts)))
    assert (await tools["bim_validate_ifc"](file_path=str(path)))["valid"]
    bad = await tools["bim_validate_ifc"](file_path=str(path), strict=True)
    assert not bad["valid"]
    assert any("IfcProject" in e for e in bad["schema_errors"])


async def test_a_broken_wall_is_reported(
    tools: Tools, house: dict[str, Any], bridge: XmlRpcBridge, tmp_path: Path
) -> None:
    """An object that FreeCAD cannot build is named, and blocks the export."""
    walls = await _walls(tools, house, outline=HOUSE)
    result = await bridge.execute_python(
        "d = FreeCAD.ActiveDocument\n"
        f"wall = d.getObject({walls[0]!r})\n"
        "wall.Base = d.addObject('Part::Feature', 'Empty')\n"
        "wall.Shape = type(wall.Shape)()\n"
        "d.recompute()"
    )
    assert result.success, result.error_traceback
    with pytest.raises(ToolError, match=f"Repair these objects first: {walls[0]}"):
        await tools["bim_export_ifc"](file_path=str(tmp_path / "broken.ifc"))


async def test_the_window_shows_the_building(
    tools: Tools, house: dict[str, Any], bridge: XmlRpcBridge
) -> None:
    """With a FreeCAD window, a screenshot shows the walls."""
    status = await bridge.get_status()
    if not status.gui_available:
        pytest.skip("FreeCAD runs without a window")
    await _walls(tools, house, outline=HOUSE)
    result = await bridge.execute_python(
        "import tempfile, os\n"
        "from PySide import QtGui\n"
        "import FreeCADGui\n"
        "view = FreeCADGui.getDocument(FreeCAD.ActiveDocument.Name).activeView()\n"
        "view.viewIsometric(); view.fitAll()\n"
        "path = os.path.join(tempfile.mkdtemp(), 'view.png')\n"
        "view.saveImage(path, 400, 300, 'White')\n"
        "image = QtGui.QImage(path)\n"
        "os.remove(path)\n"
        "white = sum(image.pixelColor(x, y).name() == '#ffffff'\n"
        "            for x in range(0, 400, 4) for y in range(0, 300, 4))\n"
        "_result_ = white / 7500"
    )
    assert result.success, result.error_traceback
    assert 0.05 < result.result < 0.9


async def test_steel_profiles(tools: Tools, house: dict[str, Any], run: Run) -> None:
    """Standard profiles have the right section, position and errors."""
    level = house["ground"]
    column = await tools["bim_create_column"](
        level=level, points=[[1000, 1000]], profile="hea200", height=3000
    )
    column_id = column["columns"][0]["id"]
    assert column["columns"][0]["profile"] == "HEA200"
    # HEA200: 5383 mm2 with fillets; FreeCAD draws it without them.
    assert await run(_volume(column_id)) == pytest.approx(3 * 0.00508, rel=0.02)
    beam = await tools["bim_create_beam"](
        level=level, start=[0, 0], end=[0, 5000], top=3000, profile="IPE200"
    )
    beam_id = beam["beam"]["id"]
    read = (
        "(lambda b: [b.XMin, b.XMax, b.YMin, b.YMax, b.ZMin, b.ZMax])"
        f"(doc.getObject({beam_id!r}).Shape.BoundBox)"
    )
    assert await run(read) == pytest.approx([-50, 50, 0, 5000, 2800, 3000], abs=0.1)
    await tools["bim_update_structure"](id=beam_id, profile="IPE300", end=[0, 4000])
    assert await run(read) == pytest.approx([-75, 75, 0, 4000, 2700, 3000], abs=0.1)
    await tools["bim_move"](ids=[beam_id], vector=[100, 0], dz=-100)
    assert await run(read) == pytest.approx([25, 175, 0, 4000, 2600, 2900], abs=0.1)
    with pytest.raises(ToolError, match=r"similar: .*HEA"):
        await tools["bim_create_column"](level=level, points=[[0, 0]], profile="HEA205")


async def test_pipes_and_ducts(tools: Tools, house: dict[str, Any], run: Run) -> None:
    """A path becomes segments and bends that follow and disappear together."""
    level = house["ground"]
    path = [[0, 0, 100], [3000, 0, 100], [3000, 2000, 100], [3000, 2000, 2500]]
    pipe = await tools["bim_create_pipe"](level=level, path=path, diameter=100)
    ids = [p["id"] for p in pipe["pipes"]]
    assert len(ids) == 3
    assert len(pipe["fittings"]) == 2
    # Each 90 degree bend replaces 2 x 100 mm by a quarter circle of 100 mm.
    metres = 3 + 2 + 2.4 - 4 * 0.1 + 2 * math.pi / 2 * 0.1
    parts = ids + pipe["fittings"]
    total = f"sum(doc.getObject(n).Shape.Volume for n in {parts!r}) / 1e9"
    assert await run(total) == pytest.approx(metres * math.pi * 0.05**2, rel=0.01)
    await tools["bim_move"](ids=ids, vector=[0, 500])
    assert await run(total) == pytest.approx(metres * math.pi * 0.05**2, rel=0.01)
    copied = await tools["bim_copy"](ids=ids, to_level=house["first"])
    assert len(copied["changes"]["created"]) >= 5
    await tools["bim_delete"](ids=[ids[2]])
    left = {e["id"] for e in (await tools["bim_query"](level=level))["elements"]}
    assert ids[0] in left
    assert ids[2] not in left
    assert pipe["fittings"][1] not in left
    middle = await tools["bim_get_element"](id=ids[1])
    assert middle["length"] == pytest.approx(1900)
    duct = await tools["bim_create_pipe"](
        level=level, kind="duct", path=path[:3], width=400, height=200
    )
    assert duct["pipes"][0]["ifc_class"] == "IfcDuctSegment"
    with pytest.raises(ToolError, match="bends need"):
        await tools["bim_create_pipe"](
            level=level, path=[[0, 0, 0], [100, 0, 0], [100, 100, 0]], diameter=100
        )


async def test_rebar_follows_its_beam(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Bars stay inside the concrete after the element changes, moves or is copied."""
    level = house["ground"]
    beam = await tools["bim_create_beam"](
        level=level, start=[0, 0], end=[3000, 3000], width=300, height=500
    )
    column = await tools["bim_create_column"](level=level, points=[[6000, 0]])
    slab = await tools["bim_create_slab"](
        level=level, outline=[[0, 8000], [4000, 8000], [4000, 11000], [0, 11000]]
    )
    hosts = [beam["beam"]["id"], column["columns"][0]["id"], slab["slab"]["id"]]
    for host in hosts:
        bars = await tools["bim_create_rebar"](host=host, amount=4, diameter=16)
        assert bars["rebar"]["amount"] == 4
        await tools["bim_create_rebar"](host=host, spacing=200, face="top")
        if host != hosts[2]:
            await tools["bim_create_rebar"](
                host=host, kind="stirrups", spacing=150, diameter=8
            )
    outside = (
        "[round(sum(s.cut(r.Host.Shape).Volume for s in r.Shape.Solids))"
        " for r in doc.Objects if hasattr(r, 'McpRebar')]"
    )
    assert await run(outside) == [0] * 8
    await tools["bim_update_structure"](id=hosts[0], end=[5000, 1000], height=400)
    await tools["bim_update_structure"](id=hosts[1], width=400, rotation=30)
    await tools["bim_move"](ids=hosts[2:], vector=[500, 500])
    assert await run(outside) == [0] * 8
    await tools["bim_copy"](ids=hosts, to_level=house["first"])
    assert await run(outside) == [0] * 16
    result = await tools["bim_delete"](ids=[hosts[0]])
    assert len(result["changes"]["deleted"]) == 4


async def test_advanced_elements_export(
    tools: Tools, house: dict[str, Any], run: Run, tmp_path: Path
) -> None:
    """Every advanced type has the right size and IFC class, and stays valid."""
    level = house["ground"]
    curtain = await tools["bim_create_curtain_wall"](
        level=level, start=[0, 0], end=[6000, 0], height=3000, panel_height=1500
    )
    assert (curtain["curtain_wall"]["columns"], curtain["curtain_wall"]["rows"]) == (
        5,
        2,
    )
    flat = await tools["bim_create_panel"](level=level, outline=HOUSE, base=100)
    assert await run(_volume(flat["panel"]["id"])) == pytest.approx(48 * 0.018)
    standing = await tools["bim_create_panel"](
        level=level, start=[0, 9000], end=[2000, 9000], height=2500, thickness=20
    )
    assert await run(_volume(standing["panel"]["id"])) == pytest.approx(0.1)
    truss = await tools["bim_create_truss"](
        level=level, start=[0, 12000], end=[8000, 12000], height=600, end_height=900
    )
    box = truss["truss"]["box"]
    assert box[1][0] - box[0][0] == pytest.approx(8000, abs=100)
    assert box[1][2] - box[0][2] == pytest.approx(900, abs=60)
    frame = await tools["bim_create_frame"](
        level=level,
        path=[[0, 15000, 0], [0, 15000, 3000], [5000, 15000, 3000], [5000, 15000, 0]],
        profile="HEA200",
    )
    assert await run(_volume(frame["frame"]["id"])) == pytest.approx(
        11 * 0.00508, rel=0.05
    )
    boiler = await tools["bim_create_equipment"](
        level=level, ifc_class="IfcBoiler", point=[1000, 1000], size=[600, 500, 900]
    )
    assert boiler["equipment"]["ifc_class"] == "IfcBoiler"
    await tools["bim_create_pipe"](
        level=level, path=[[0, 0, 50], [2000, 0, 50], [2000, 2000, 50]]
    )
    await tools["bim_create_pipe"](
        level=level,
        kind="duct",
        path=[[0, 0, 2500], [2000, 0, 2500], [2000, 2000, 2500]],
        width=300,
        height=200,
    )
    beam = await tools["bim_create_beam"](level=level, start=[0, 500], end=[4000, 500])
    await tools["bim_create_rebar"](host=beam["beam"]["id"], amount=3)
    await tools["bim_create_column"](level=level, points=[[0, 0]], profile="HEB200")
    assert (await tools["bim_get_plan_view"](level=level)) is not None
    for schema in ("IFC4", "IFC2X3"):
        path = tmp_path / f"{schema}.ifc"
        result = await tools["bim_export_ifc"](file_path=str(path), schema=schema)
        assert result["complete"], (result["missing"], result["class_changed"])
        checked = await tools["bim_validate_ifc"](file_path=str(path), strict=True)
        assert checked["valid"], (schema, "\n".join(checked["schema_errors"]))
        if schema == "IFC4":
            for name, count in {
                "IfcCurtainWall": 1,
                "IfcPlate": 2,
                "IfcElementAssembly": 1,
                "IfcMember": 1,
                "IfcBoiler": 1,
                "IfcPipeSegment": 2,
                "IfcPipeFitting": 1,
                "IfcDuctSegment": 2,
                "IfcDuctFitting": 1,
                "IfcReinforcingBar": 1,
                "IfcColumn": 1,
            }.items():
                assert checked["elements"].get(name, 0) >= count, name


async def test_advanced_elements_move_copy_and_delete(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Curtain walls, panels, trusses, frames and equipment move as a whole."""
    level = house["ground"]
    created = [
        (
            await tools["bim_create_curtain_wall"](
                level=level, start=[0, 0], end=[6000, 0], height=3000
            )
        )["curtain_wall"],
        (await tools["bim_create_panel"](level=level, outline=HOUSE))["panel"],
        (
            await tools["bim_create_truss"](
                level=level, start=[0, 12000], end=[8000, 12000], height=600
            )
        )["truss"],
        (
            await tools["bim_create_frame"](
                level=level,
                path=[[0, 15000, 0], [0, 15000, 3000], [5000, 15000, 3000]],
                profile="HEA200",
            )
        )["frame"],
        (
            await tools["bim_create_equipment"](
                level=level,
                ifc_class="IfcBoiler",
                point=[1000, 1000],
                size=[600, 500, 900],
            )
        )["equipment"],
    ]
    for element in created:
        name = element["id"]
        read = (
            "(lambda s: [s.BoundBox.XMin, s.BoundBox.YMax, s.BoundBox.ZMin,"
            f" s.Volume / 1e6])(doc.getObject({name!r}).Shape)"
        )
        before = await run(read)
        await tools["bim_move"](ids=[name], vector=[250, -100], dz=50)
        after = await run(read)
        expected = [before[0] + 250, before[1] - 100, before[2] + 50, before[3]]
        assert after == pytest.approx(expected, abs=0.5), name
        copied = await tools["bim_copy"](ids=[name], vector=[0, 20000])
        assert copied["changes"]["created"], name
        await tools["bim_delete"](ids=[name])
        assert await run(f"doc.getObject({name!r}) is None"), name


async def test_door_positions_and_rooms_reached_by_stairs(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Positions count from the west or south; stairs count as access."""
    rooms = [
        {"name": "Hall", "origin": [0, 0], "size": [2000, 6000]},
        {"name": "Bath", "origin": [0, 6000], "size": [2000, 2000]},
        {"name": "Living", "origin": [2000, 0], "size": [4000, 8000]},
    ]
    made = await tools["bim_create_layout"](
        level=house["ground"],
        rooms=rooms,
        doors=[
            {"room": "Hall", "side": "south", "width": 1000, "position": 200},
            {"between": ["Hall", "Bath"], "width": 800, "position": 300},
            {"between": ["Bath", "Living"], "width": 800, "position": 100},
            {"room": "Living", "side": "north", "width": 900, "position": 400},
            {"room": "Living", "side": "east", "width": 900, "position": 500},
        ],
    )
    boxes = [
        await run(
            f"(lambda b: [b.XMin, b.YMin])(doc.getObject({o['id']!r}).Shape.BoundBox)"
        )
        for o in made["openings"]
    ]
    # Inside corners: 150 mm at outer walls, 60 mm at inner walls.
    assert boxes[0][0] == pytest.approx(350, abs=1)
    assert boxes[1][0] == pytest.approx(450, abs=1)
    assert boxes[2][1] == pytest.approx(6160, abs=1)
    assert boxes[3][0] == pytest.approx(2460, abs=1)
    assert boxes[4][1] == pytest.approx(650, abs=1)
    with pytest.raises(ToolError, match="from its west end"):
        await tools["bim_create_layout"](
            level=house["first"],
            rooms=rooms,
            doors=[{"between": ["Hall", "Bath"], "width": 800, "position": 1500}],
        )
    await tools["bim_create_layout"](level=house["first"], rooms=rooms[:1])
    check = await tools["bim_check_layout"](level=house["first"])
    assert [p.split(") ")[1] for p in check["problems"]] == ["has no door"]
    await tools["bim_create_stairs"](
        level=house["ground"], start=[150, 1000], direction=90, width=900
    )
    assert (await tools["bim_check_layout"](level=house["first"]))["ok"]


async def test_parapet_beside_a_higher_corner(
    tools: Tools, house: dict[str, Any], run: Run
) -> None:
    """Lower walls end at a corner; they do not open it."""
    level = house["ground"]
    main = await tools["bim_create_walls"](
        level=level, outline=[[0, 0], [4000, 0], [4000, 6000], [0, 6000]], thickness=300
    )
    ids = [w["id"] for w in main["walls"]]
    total = f"sum(doc.getObject(n).Shape.Volume for n in {ids!r}) / 1e9"
    before = await run(total)
    assert before == pytest.approx((4.3 * 6.3 - 3.7 * 5.7) * 2.8, rel=1e-6)
    parapet = await tools["bim_create_walls"](
        level=level,
        path=[[4000, 0], [7000, 0], [7000, 6000], [4000, 6000]],
        thickness=200,
        height=1000,
    )
    assert await run(total) == pytest.approx(before, rel=1e-9)
    first = parapet["walls"][0]["id"]
    west = await run(f"doc.getObject({first!r}).Shape.BoundBox.XMin")
    assert west == pytest.approx(4150, abs=0.1)


async def test_layers_on_many_walls_keep_openings(
    tools: Tools, house: dict[str, Any]
) -> None:
    """New layers change all walls at once and leave the windows in place."""
    level = house["ground"]
    walls = await tools["bim_create_walls"](level=level, outline=HOUSE, thickness=300)
    ids = [w["id"] for w in walls["walls"]]
    window = await tools["bim_add_opening"](wall=ids[0], offset=1000, width=1500)
    layers = [
        {"material": "Brick", "thickness": 250},
        {"material": "Insulation", "thickness": 150},
    ]
    await tools["bim_set_material"](ids=ids, layers=layers)
    for name in ids:
        assert (await tools["bim_get_element"](id=name))["thickness"] == 400
    after = await tools["bim_get_element"](id=window["opening"]["id"])
    assert after["offset"] == pytest.approx(1000)
    assert after["width"] == pytest.approx(1500)


async def test_import_an_ifc_file(
    tools: Tools, house: dict[str, Any], run: Run, tmp_path: Path
) -> None:
    """An imported file is complete, readable, separate and removable."""
    if not (await tools["bim_get_capabilities"]())["ifc_import"]:
        pytest.skip("This FreeCAD build cannot import IFC")
    level = house["ground"]
    await tools["bim_create_layout"](
        level=level, rooms=ROOMS, doors=DOORS, windows=WINDOWS
    )
    walls = (await tools["bim_query"](ifc_class="IfcWall"))["elements"]
    await tools["bim_set_properties"](
        ids=[walls[0]["id"]], property_sets={"Pset_WallCommon": {"FireRating": "R60"}}
    )
    own = await tools["bim_get_quantities"]()
    names = [w["id"] for w in walls]
    volume = await run(f"sum(doc.getObject(n).Shape.Volume for n in {names!r}) / 1e9")
    for schema in ("IFC4", "IFC2X3"):
        path = str(tmp_path / f"{schema}.ifc")
        await tools["bim_export_ifc"](file_path=path, schema=schema)
        result = await tools["bim_import_ifc"](file_path=path)
        project = result["imported"]
        assert project["schema"] == schema
        assert project["elements"]["IfcWall"] == len(walls)
        assert project["elements"]["IfcDoor"] == len(DOORS)
        assert project["elements"]["IfcSpace"] == len(ROOMS)
        assert [x["elevation"] for x in project["levels"]] == [0, 2800]
        assert not result["warnings"]
        found = await tools["bim_query"](imported=True, ifc_class="IfcWall")
        assert sum(w["volume_m3"] for w in found["elements"]) == pytest.approx(
            volume, rel=1e-3
        )
        rated = await tools["bim_query"](
            imported=True,
            where=[{"field": "Pset_WallCommon.FireRating", "value": "R60"}],
        )
        # FreeCAD makes the name unique, because the original is still there.
        assert len(rated["elements"]) == 1
        wall = rated["elements"][0]["id"]
        sets = (await tools["bim_get_element"](id=wall))["property_sets"]
        assert sets["Pset_WallCommon"]["FireRating"] == "R60"
        # The building itself is unchanged and its tools ignore the import.
        assert await tools["bim_get_quantities"]() == own
        with pytest.raises(ToolError, match="imported IFC file"):
            await tools["bim_update_wall"](id=wall, height=1000)
        with pytest.raises(ToolError, match="whole import"):
            await tools["bim_delete"](ids=[wall])
        again = await tools["bim_export_ifc"](file_path=str(tmp_path / "again.ifc"))
        assert again["exported"]["IfcWall"] == len(walls)
        assert "not_exported" in again
        structure = await tools["bim_get_structure"]()
        assert [p["id"] for p in structure["imported_ifc"]] == [project["id"]]
        await tools["bim_delete"](ids=[project["id"]])
        left = "[o.Name for o in doc.Objects if 'StepId' in o.PropertiesList]"
        assert await run(left) == []
        assert await tools["bim_get_quantities"]() == own


async def test_exported_door_sizes_are_in_file_units(
    tools: Tools, house: dict[str, Any], tmp_path: Path
) -> None:
    """Other programs read door and window sizes from these two values."""
    walls = await tools["bim_create_walls"](level=house["ground"], outline=HOUSE)
    await tools["bim_add_opening"](
        wall=walls["walls"][0]["id"], kind="door", offset=1000, width=900
    )
    for schema in ("IFC4", "IFC2X3"):
        path = tmp_path / f"{schema}.ifc"
        await tools["bim_export_ifc"](file_path=str(path), schema=schema)
        line = next(x for x in path.read_text().splitlines() if "=IFCDOOR(" in x)
        assert ",2.1" in line
        assert ",0.9" in line


async def test_furniture_from_a_parts_library(
    tools: Tools, house: dict[str, Any], bridge: XmlRpcBridge, tmp_path: Path
) -> None:
    """Items stand on the floor with their back to the wall and a fitting class."""
    folder = tmp_path / "Industrial Design" / "Things"
    folder.mkdir(parents=True)
    # Like many library items: a zero point in the wrong place, front to the south.
    script = f"""
import FreeCAD, Part
settings = FreeCAD.ParamGet("User parameter:Plugins/parts_library")
_result_ = settings.GetString("destination", "")
settings.SetString("destination", {str(tmp_path)!r})
active = FreeCAD.ActiveDocument.Name
body = Part.makeBox(600, 500, 2000, FreeCAD.Vector(100, 200, -900))
knob = Part.makeBox(20, 100, 20, FreeCAD.Vector(150, 100, 0))
Part.makeCompound([body, knob]).exportStep({str(folder / "Fridge_600mm.step")!r})
other = FreeCAD.newDocument("McpItem", hidden=True)
other.addObject("Part::Box", "Seat").Length = 400
hidden = other.addObject("Part::Box", "Hidden")
hidden.Length = 9000
hidden.Visibility = False
other.recompute()
other.saveAs({str(folder / "Oak-Chair.FCStd")!r})
FreeCAD.closeDocument(other.Name)
FreeCAD.setActiveDocument(active)
"""
    made = await bridge.execute_python(script)
    assert made.success, made.error_traceback
    try:
        found = await tools["bim_find_furniture"](query="fridge")
        fridge = "Industrial Design/Things/Fridge_600mm"
        assert found["items"] == [{"item": fridge, "ifc_class": "IfcElectricAppliance"}]
        layout = await tools["bim_create_layout"](
            level=house["ground"],
            rooms=[{"name": "Kitchen", "origin": [0, 0], "size": [4000, 3000]}],
            doors=[{"room": "Kitchen", "side": "south", "position": 0}],
            outer_thickness=200,
        )
        room = layout["rooms"][0]["id"]
        # Inner faces of the room are 100 mm inside its outline.
        for side, box in {
            "north": [[100, 2300, 0], [700, 2900, 2000]],
            "east": [[3300, 100, 0], [3900, 700, 2000]],
        }.items():
            placed = await tools["bim_place_furniture"](
                item=fridge, room=room, side=side, position=0, dry_run=True
            )
            assert placed["size"] == [600, 600, 2000]
            assert placed["furniture"]["box"] == box
            assert not placed["warnings"]
        near_door = await tools["bim_place_furniture"](
            item=fridge, room=room, side="west", position=0, dry_run=True
        )
        assert "less than 600 mm" in near_door["warnings"][0]
        with pytest.raises(ToolError, match="does not fit"):
            await tools["bim_place_furniture"](
                item=fridge, room=room, side="north", position=3500
            )
        kept = await tools["bim_place_furniture"](item=fridge, room=room, side="north")
        chair = await tools["bim_place_furniture"](
            item="Oak-Chair", point=[2000, 2600], level=house["ground"]
        )
        assert chair["size"] == [400, 10, 10]  # without the hidden object
        assert "overlaps" in chair["warnings"][0]
        for bad in ("../secret", str(folder / "Fridge_600mm.step"), "Sofa"):
            with pytest.raises(ToolError, match="no item"):
                await tools["bim_place_furniture"](item=bad, room=room, side="north")
        path = str(tmp_path / "furniture.ifc")
        report = await tools["bim_export_ifc"](file_path=path)
        assert report["complete"] and report["valid"], report
        assert report["exported"]["IfcFurniture"] == 1
        assert report["exported"]["IfcElectricAppliance"] == 1
        report = await tools["bim_export_ifc"](file_path=path, schema="IFC2X3")
        assert report["complete"] and report["valid"], report
        await tools["bim_delete"](
            ids=[kept["furniture"]["id"], chair["furniture"]["id"]]
        )
    finally:
        await bridge.execute_python(
            'FreeCAD.ParamGet("User parameter:Plugins/parts_library").SetString('
            f'"destination", {made.result!r})'
        )


async def test_bill_of_materials_follows_the_building(tools, house, bridge):
    update = tools["bim_update_bill_of_materials"]

    async def sheet(code: str) -> object:
        script = f"""
import FreeCAD
doc = FreeCAD.ActiveDocument
s = next(o for o in doc.Objects if "McpBill" in o.PropertiesList)
_result_ = None
{code}
"""
        done = await bridge.execute_python(script)
        assert done.success, done.error_traceback
        return done.result

    def row(bill: dict, item: str, size: str = "") -> dict:
        (found,) = (r for r in bill["items"] if r["item"] == item and size in r["size"])
        return found

    layout = await tools["bim_create_layout"](
        level=house["ground"],
        rooms=[{"name": "Hall", "origin": [0, 0], "size": [5000, 4000]}],
        doors=[{"room": "Hall", "side": "south", "width": 900}],
        windows=[{"room": "Hall", "side": "north", "width": 1200, "height": 1000}],
        outer_thickness=300,
    )
    walls = layout["walls"]
    ids = [w["id"] if isinstance(w, dict) else w for w in walls]
    await tools["bim_set_material"](
        ids=ids,
        layers=[
            {"material": "Brick", "thickness": 200},
            {"material": "Wool", "thickness": 100},
        ],
    )
    preview = await update(dry_run=True)
    assert preview["created"]
    bill = await update(
        prices=[
            {"item": "Brick", "price": 40},
            {"item": "wool", "price": 100, "per": "m3"},
            {"item": "Door", "price": 350.5},
        ],
        currency="EUR",
    )
    assert bill["created"]
    brick, wool = row(bill, "Brick"), row(bill, "Wool")
    assert brick["area_m2"] == wool["area_m2"]
    assert brick["volume_m3"] == pytest.approx(2 * wool["volume_m3"], abs=0.002)
    quantities = (await tools["bim_get_quantities"]())["rows"]
    volume = sum(r["volume_m3"] for r in quantities if r["ifc_class"] == "IfcWall")
    assert brick["volume_m3"] + wool["volume_m3"] == pytest.approx(volume, abs=0.01)
    total = brick["area_m2"] * 40 + wool["volume_m3"] * 100 + 350.5
    assert bill["cost"]["Whole house"] == pytest.approx(total, abs=0.01)
    assert await sheet(
        "_result_ = all(str(s.getContents(f'I{r}')).startswith('=') "
        f"for r in ({brick['row']}, {row(bill, 'Door')['row']}))"
    )

    # The user types a price, a note, an own row and a formula beside the bill.
    window = row(bill, "Window")
    await sheet(
        f"s.set('H{window['row']}', '200'); s.set('J{window['row']}', 'white')\n"
        f"s.insertRows('{wool['row'] + 1}', 1)\n"
        f"s.set('A{wool['row'] + 1}', 'Paint'); s.set('I{wool['row'] + 1}', '10')\n"
        f"s.set('L1', '=H{window['row'] + 1}'); doc.recompute()"
    )
    with_window = await update()
    assert not with_window["created"]
    assert with_window["cost"]["Whole house"] == pytest.approx(total + 210, abs=0.01)
    assert with_window["currency"] == "EUR"
    assert (await update())["items"] == with_window["items"]

    # A second storey adds rows and a block; everything of the user stays.
    await tools["bim_copy"](from_level=house["ground"], to_level=house["first"])
    both = await update()
    assert row(both, "Door")["count"] == 2
    assert row(both, "Brick")["price"] == 40
    assert len(both["cost"]) == 3
    assert both["cost"]["Whole house"] == pytest.approx(
        sum(v for k, v in both["cost"].items() if k != "Whole house") + 10, abs=0.01
    )
    line = row(both, "Window")["row"]
    assert await sheet(f"_result_ = [s.J{line}, s.L1]") == ["white", 200]
    await sheet("doc.undo(); doc.recompute()")
    assert await sheet(f"_result_ = s.C{window['row'] + 1}") == 1

    # Where a slab runs through the top of the walls, it counts once, as slab.
    await tools["bim_create_slab"](level=house["first"], outline="walls", thickness=200)
    cut = await update()
    assert row(cut, "Brick")["area_m2"] < row(both, "Brick")["area_m2"]
    overlap = """
slab = next(o for o in doc.Objects if getattr(o, "McpKind", "") == "slab").Shape
walls = [o.Shape for o in doc.Objects if o.Name.startswith("Wall") and o.Shape.Solids]
_result_ = sum(w.common(slab).Volume for w in walls) / 1e9
assert _result_ > 0.5"""
    model = (await tools["bim_get_quantities"]())["rows"]
    solid = sum(
        r["volume_m3"] for r in model if r["ifc_class"] in ("IfcWall", "IfcSlab")
    )
    listed = sum(i["volume_m3"] for i in cut["items"] if "volume_m3" in i)
    assert await sheet(overlap) == pytest.approx(solid - listed, abs=0.01)
    text = await sheet("_result_ = [s.A5, s.A6]")
    assert text == ["    Walls, slabs and roofs", "        Brick"]

    # A price outlives its item, and a mistyped cell does not block other work.
    windows = (await tools["bim_query"](ifc_class="IfcWindow"))["elements"]
    await tools["bim_delete"](ids=[w["id"] for w in windows])
    assert "Window" not in [r["item"] for r in (await update())["items"]]
    await tools["bim_add_opening"](
        wall=ids[0], offset=3000, width=1200, height=1000, sill=900
    )
    again = await update()
    assert row(again, "Window")["price"] == 200
    line = row(again, "Brick")["row"]
    await sheet(f"s.set('H{line}', 'abc'); doc.recompute()")
    assert "error" in (await update())["warnings"][0]
    await tools["bim_add_level"](name="Attic")
    for bad, message in (
        ({"item": "Gold", "price": 1}, "no item"),
        ({"item": "Brick", "price": -1}, "0 or more"),
    ):
        with pytest.raises(ToolError, match=message):
            await update(prices=[bad])
