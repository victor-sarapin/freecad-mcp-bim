"""Unit tests for the BIM tools and the parts of the runtime without FreeCAD."""

import ast
import json
import re
from inspect import signature
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from freecad_mcp.bridge.base import ExecutionResult
from freecad_mcp.tools import TOOL_GROUPS, register_all_tools
from freecad_mcp.tools.bim import BIM_API_VERSION, build_bim_code, register_bim_tools

RUNTIME = (
    Path(__file__).parents[2]
    / "freecad/RobustMCPBridge/freecad_mcp_bridge/bim_runtime.py"
)


def _result(**kwargs: Any) -> ExecutionResult:
    values = {
        "success": True,
        "result": None,
        "stdout": "",
        "stderr": "",
        "execution_time_ms": 1.0,
        "error_type": None,
        "error_traceback": None,
    }
    return ExecutionResult(**{**values, **kwargs})


@pytest.fixture
def bridge() -> MagicMock:
    mock = MagicMock()
    mock.execute_python = AsyncMock(return_value=_result(result={"ok": True}))
    return mock


@pytest.fixture
def tools(bridge: MagicMock) -> dict[str, Any]:
    result: dict[str, Any] = {}
    mcp = MagicMock()
    mcp.tool = lambda **_kwargs: lambda f: result.setdefault(f.__name__, f)

    async def get_bridge() -> MagicMock:
        return bridge

    register_bim_tools(mcp, get_bridge)
    return result


def _payload(code: str) -> dict[str, Any]:
    match = re.search(r"_json\.loads\((.+)\)\)\n", code)
    assert match
    return json.loads(ast.literal_eval(match.group(1)))


def _constant(name: str) -> Any:
    for node in ast.parse(RUNTIME.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:  # type: ignore[attr-defined]
            return ast.literal_eval(node.value)
    raise AssertionError(name)


def _operations() -> dict[str, bool]:
    """Registered operations, and whether each changes the document."""
    source = RUNTIME.read_text(encoding="utf-8")
    found = re.findall(r'^@_operation\("(\w+)", changes=(\w+)\)', source, re.M)
    return {name: changes == "True" for name, changes in found}


def test_values_cannot_inject_code() -> None:
    nasty = "x')); import os; os.system('echo pwned'); (('"
    code = build_bim_code("get_element", {"id": nasty})
    compile(code, "<bim>", "exec")
    assert _payload(code) == {"id": nasty}


def test_server_and_runtime_agree(tools: dict[str, Any]) -> None:
    """Same version, same operations and exactly the same argument names."""
    assert _constant("BIM_API_VERSION") == BIM_API_VERSION
    operations, arguments = _operations(), _constant("_ARGUMENTS")
    assert set(operations) == set(arguments)
    names = {
        n.removeprefix("bim_").replace("get_capabilities", "capabilities"): n
        for n in tools
    }
    assert set(names) == set(operations)
    for operation, tool in names.items():
        given = list(signature(tools[tool]).parameters)
        assert ("dry_run" in given) == operations[operation], operation
        assert [g for g in given if g not in ("doc_name", "dry_run")] == arguments[
            operation
        ].split()


@pytest.mark.asyncio
async def test_only_given_arguments_are_sent(
    tools: dict[str, Any], bridge: MagicMock
) -> None:
    await tools["bim_update_wall"](id="Wall", height="3 m")
    code = bridge.execute_python.call_args.args[0]
    assert "'update_wall'" in code
    assert _payload(code) == {
        "id": "Wall",
        "height": "3 m",
        "move_connected": True,
        "dry_run": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("traceback", "message"),
    [
        (
            "Traceback (most recent call last):\n  File x\n"
            "freecad_mcp_bridge.bim_runtime.BimError: No object 'Wall9'\n",
            "No object 'Wall9'",
        ),
        (
            "Traceback\nRuntimeError: Incompatible BIM interface: update it\n",
            "Incompatible BIM interface: update it",
        ),
    ],
)
async def test_expected_errors_are_one_line(
    tools: dict[str, Any], bridge: MagicMock, traceback: str, message: str
) -> None:
    bridge.execute_python.return_value = _result(
        success=False, error_traceback=traceback
    )
    with pytest.raises(ToolError) as error:
        await tools["bim_get_element"](id="Wall9")
    assert str(error.value) == message


@pytest.mark.asyncio
async def test_unexpected_errors_keep_their_traceback(
    tools: dict[str, Any], bridge: MagicMock
) -> None:
    trace = "Traceback\n  File x, line 3\nKeyError: 'q'"
    bridge.execute_python.return_value = _result(success=False, error_traceback=trace)
    with pytest.raises(ToolError, match="line 3"):
        await tools["bim_get_areas"]()


def test_old_bridge_asks_for_an_update() -> None:
    with pytest.raises(RuntimeError, match="updated Robust MCP Bridge"):
        exec(build_bim_code("get_areas", {}), {})  # noqa: S102


@pytest.mark.asyncio
async def test_plan_view_returns_an_image(
    tools: dict[str, Any], bridge: MagicMock
) -> None:
    bridge.execute_python.return_value = _result(
        result={"level": "L", "format": "png", "data": "aGk="}
    )
    result = await tools["bim_get_plan_view"]()
    assert result.content[0].mime_type == "image/png"
    assert result.structured_content == {"level": "L", "format": "png"}


async def _names(groups: str) -> set[str]:
    server: Any = MCPServer(name="test")
    register_all_tools(server, AsyncMock(), groups=groups)
    return {tool.name for tool in await server.list_tools()}


@pytest.mark.asyncio
async def test_tool_groups() -> None:
    """A selection keeps documents and undo, and leaves the other tools out."""
    everything, bim = await _names("all"), await _names(" BIM ")
    assert bim < everything
    assert {"bim_create_layout", "create_document", "undo"} <= bim
    assert not any(name.startswith("cam_") for name in bim)
    assert await _names("") == everything
    with pytest.raises(ValueError, match="Unknown tool groups"):
        await _names("bim,walls")
    assert "bim" in TOOL_GROUPS


@pytest.mark.asyncio
async def test_misspelled_nested_arguments_are_refused() -> None:
    """Rooms, layers and conditions accept only the documented keys."""
    server: Any = MCPServer(name="test")

    async def get_bridge() -> Any:
        raise AssertionError("must not reach FreeCAD")

    register_bim_tools(server, get_bridge)
    rooms = [{"name": "Hall", "originn": [0, 0], "size": [3000, 3000]}]
    with pytest.raises(ToolError, match="originn"):
        await server.call_tool("bim_create_layout", {"rooms": rooms})


def test_instructions_only_when_bim_is_chosen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clients such as OpenCode show the server's instructions to the model."""
    from freecad_mcp.server import _instructions

    monkeypatch.delenv("FREECAD_TOOL_GROUPS", raising=False)
    assert _instructions() is None
    monkeypatch.setenv("FREECAD_TOOL_GROUPS", "export, BIM")
    assert "bim_create_layout" in (_instructions() or "")
