"""Check which IFC features work in this FreeCAD.

Run it in FreeCAD (Macro > Macros, or drag the file into the window) or with
``freecadcmd check_ifc_support.py``. It uses its own documents and temporary
files, and prints one line per feature. Repeat it after each FreeCAD update.
"""

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import FreeCAD

if TYPE_CHECKING:
    from collections.abc import Callable


def _building() -> Any:
    import Arch
    import Draft

    doc = FreeCAD.newDocument("IfcCheck")
    line = Draft.make_line(FreeCAD.Vector(0, 0, 0), FreeCAD.Vector(4000, 0, 0))
    wall = Arch.makeWall(line, width=200, height=3000)
    window = Arch.makeWindowPreset(
        "Fixed", width=1000, height=1000, h1=50, h2=50, h3=50, w1=50, w2=50, o1=0, o2=0
    )
    window.Hosts = [wall]
    level = Arch.makeFloor([wall])
    doc.recompute()
    return level


def _export(folder: Path) -> str:
    from importers import exportIFC

    level = _building()
    path = folder / "check.ifc"
    exportIFC.export([level], str(path))
    import ifcopenshell

    model = ifcopenshell.open(str(path))
    counts = {c: len(model.by_type(c)) for c in ("IfcWall", "IfcWindow")}
    if counts != {"IfcWall": 1, "IfcWindow": 1}:
        raise RuntimeError(f"the file has {counts}")
    return model.schema


def _import(folder: Path) -> str:
    from importers import importIFC

    doc = FreeCAD.newDocument("IfcCheck")
    importIFC.insert(str(folder / "check.ifc"), doc.Name)
    if not doc.Objects:
        raise RuntimeError("nothing was imported")
    return f"{len(doc.Objects)} objects"


def _native(_folder: Path) -> str:
    from nativeifc import ifc_tools

    doc = FreeCAD.newDocument("IfcCheck")
    project = ifc_tools.create_document_object(doc, silent=True)
    doc.recompute()
    return str(project.Label)


def main() -> None:
    """Run the three checks and print the results."""
    import ifcopenshell

    report = [
        f"FreeCAD {'.'.join(FreeCAD.Version()[:3])}, "
        f"IfcOpenShell {ifcopenshell.version}"
    ]
    checks: dict[str, Callable[[Path], str]] = {
        "Export": _export,
        "Import": _import,
        "Native IFC project": _native,
    }
    with tempfile.TemporaryDirectory(prefix="freecad-ifc-check-") as folder:
        for name, check in checks.items():
            before = set(FreeCAD.listDocuments())
            try:
                report.append(f"{name}: works ({check(Path(folder))})")
            except Exception as error:
                report.append(f"{name}: FAILS ({type(error).__name__}: {error})")
            for document in set(FreeCAD.listDocuments()) - before:
                FreeCAD.closeDocument(document)
    FreeCAD.Console.PrintMessage("\n".join(["", *report, ""]))


main()
