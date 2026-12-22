"""MCP tool implementations for FreeCAD.

This package contains all MCP tool definitions for interacting with FreeCAD.
Tools are organized by category:

- execution: Python code execution tools
- bim: BIM tools (levels, walls, openings, rooms, IFC files)
- cam: CAM workbench tools (jobs, tools, operations, dressups, G-code)
- documents: Document management tools
- objects: Object creation and manipulation tools
- partdesign: PartDesign workbench tools
- spreadsheet: Spreadsheet workbench tools for parametric design
- draft: Draft workbench tools (ShapeString for 3D text)
- export: Export functionality tools
- macros: Macro management tools
- view: View and screenshot tools
- validation: Object and document validation tools
"""

from collections.abc import Awaitable, Callable
from typing import Any

from freecad_mcp.tools.bim import register_bim_tools
from freecad_mcp.tools.cam import register_cam_tools
from freecad_mcp.tools.documents import register_document_tools
from freecad_mcp.tools.draft import register_draft_tools
from freecad_mcp.tools.execution import register_execution_tools
from freecad_mcp.tools.export import register_export_tools
from freecad_mcp.tools.macros import register_macro_tools
from freecad_mcp.tools.objects import register_object_tools
from freecad_mcp.tools.partdesign import register_partdesign_tools
from freecad_mcp.tools.spreadsheet import register_spreadsheet_tools
from freecad_mcp.tools.validation import register_validation_tools
from freecad_mcp.tools.view import register_view_tools

__all__ = [
    "TOOL_GROUPS",
    "register_all_tools",
    "register_bim_tools",
    "register_cam_tools",
    "register_document_tools",
    "register_draft_tools",
    "register_execution_tools",
    "register_export_tools",
    "register_macro_tools",
    "register_object_tools",
    "register_partdesign_tools",
    "register_spreadsheet_tools",
    "register_validation_tools",
    "register_view_tools",
]


# Groups that can execute code need to know whether that is allowed.
_UNSAFE_GROUPS = {"execution", "macros", "validation"}
_ALWAYS = {"execution", "documents", "view"}

TOOL_GROUPS: dict[str, Callable[..., None]] = {
    "execution": register_execution_tools,
    "documents": register_document_tools,
    "objects": register_object_tools,
    "partdesign": register_partdesign_tools,
    "spreadsheet": register_spreadsheet_tools,
    "draft": register_draft_tools,
    "export": register_export_tools,
    "cam": register_cam_tools,
    "bim": register_bim_tools,
    "macros": register_macro_tools,
    "view": register_view_tools,
    "validation": register_validation_tools,
}


def _selected_groups(groups: str) -> set[str]:
    """Read a comma-separated list of tool groups."""
    names = {name.strip().lower() for name in groups.split(",") if name.strip()}
    if not names or "all" in names:
        return set(TOOL_GROUPS)
    unknown = names - set(TOOL_GROUPS)
    if unknown:
        raise ValueError(
            f"Unknown tool groups in FREECAD_TOOL_GROUPS: {', '.join(sorted(unknown))}."
            f" Use all, or some of: {', '.join(TOOL_GROUPS)}"
        )
    return names | _ALWAYS


def register_all_tools(
    mcp: Any,
    get_bridge_func: Callable[[], Awaitable[Any]],
    *,
    allow_unsafe_code: bool = False,
    groups: str = "all",
) -> None:
    """Register the FreeCAD tools with the Robust MCP Server.

    Args:
        mcp: The MCPServer instance (Any to keep registration modules decoupled).
        get_bridge_func: Async function returning the active bridge connection.
        allow_unsafe_code: Whether to expose tools that execute arbitrary code.
        groups: Comma-separated tool groups, or "all". The execution,
            documents and view groups are always included.
    """
    selected = _selected_groups(groups)
    for name, register in TOOL_GROUPS.items():
        if name not in selected:
            continue
        if name in _UNSAFE_GROUPS:
            register(mcp, get_bridge_func, allow_unsafe_code=allow_unsafe_code)
        else:
            register(mcp, get_bridge_func)
