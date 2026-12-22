"""Tests for the bridge's activity log and freeze report."""

import importlib.util
import time
from pathlib import Path
from types import ModuleType

import pytest

SOURCE = (
    Path(__file__).parents[2]
    / "freecad/RobustMCPBridge/freecad_mcp_bridge/activity_log.py"
)


@pytest.fixture
def module() -> ModuleType:
    """Load the module without FreeCAD."""
    spec = importlib.util.spec_from_file_location("test_activity_log", SOURCE)
    assert spec is not None
    assert spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_writes_lines_and_rotates(module: ModuleType, tmp_path: Path) -> None:
    """Notes stay on one line and a long file is set aside."""
    log = module.ActivityLog()
    log.note("ignored before open")
    log.open(tmp_path)
    log.note("update_room\nstarted")
    log.close()
    path = tmp_path / module.FILE_NAME
    lines = path.read_text().splitlines()
    assert [line[20:] for line in lines] == [
        "bridge started",
        "update_room started",
        "bridge stopped",
    ]
    path.write_text("x" * (module.MAX_BYTES + 1))
    log.open(tmp_path)
    log.close()
    assert path.stat().st_size < 200
    assert len(list(tmp_path.iterdir())) == 2


def test_reports_a_frozen_main_thread(
    module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread dump appears when the heartbeat stops, and only then."""
    monkeypatch.setattr(module, "FREEZE_SECONDS", 0.3)
    log = module.ActivityLog()
    log.open(tmp_path)
    path = tmp_path / module.FILE_NAME
    for _ in range(4):
        log.alive()
        time.sleep(0.1)
    assert "Timeout" not in path.read_text()

    def stuck_here() -> None:
        time.sleep(0.6)

    stuck_here()
    log.alive()
    log.close()
    text = path.read_text()
    assert "stuck_here" in text
    assert "responds again" in text


def test_an_unusable_folder_is_ignored(module: ModuleType, tmp_path: Path) -> None:
    """Logging never stops the bridge from starting."""
    blocker = tmp_path / "file"
    blocker.write_text("")
    log = module.ActivityLog()
    log.open(blocker)
    log.note("x")
    log.alive()
    log.close()
    assert log.path is None
