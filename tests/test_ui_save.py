"""Збереження форми у YAML без втрати коментарів (задача ui/04)."""

import difflib
import json
import shutil
from pathlib import Path

import pytest
import yaml

from avia.config import load_project
from avia.ui.server import Workspace
from avia.ui.yamlio import dump_merged

ROOT = Path(__file__).parent.parent
EXAMPLE_FILES = sorted(
    p for ex in ("glider", "foam800", "free800") for p in (ROOT / "examples" / ex).glob("*.yaml")
)


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_unchanged_data_gives_identical_text(path):
    text = path.read_text(encoding="utf-8")
    assert dump_merged(text, yaml.safe_load(text)) == text


def changed_lines(before: str, after: str) -> list[str]:
    return [
        ln
        for ln in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
        if ln[:1] in "+-" and not ln.startswith(("+++", "---"))
    ]


def test_one_field_changes_one_line_and_keeps_comments():
    text = (ROOT / "examples/free800/project.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    data["wing"]["root_chord"] = 125
    data["fuselage"]["side"][1]["top"] = 15
    out = dump_merged(text, data)
    diff = changed_lines(text, out)
    assert sorted(diff) == sorted(
        [
            "-  root_chord: 120",
            "-    - {x: -80,  top: 14, bottom: -26}",
            "+  root_chord: 125",
            "+    - {x: -80, top: 15, bottom: -26}",
        ]
    )
    assert out.startswith("# yaml-language-server:")
    assert "# Вільнолітаючий планер" in out
    assert yaml.safe_load(out) == data


def test_add_and_remove_list_items():
    text = (ROOT / "examples/free800/project.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    data["wing"]["panels"].append({"length": 50, "tip_chord": 80, "dihedral_deg": 20})
    data["fuselage"]["plan"].pop(1)
    out = dump_merged(text, data)
    assert yaml.safe_load(out) == data
    assert "# центроплан, плаский" in out


@pytest.fixture
def ws(tmp_path):
    dst = tmp_path / "free800"
    shutil.copytree(ROOT / "examples/free800", dst, ignore=shutil.ignore_patterns("out"))
    return Workspace(dst)


def form_data(ws):
    return json.loads(json.dumps(ws.project_data()["data"]))  # як з браузера


def test_save_without_changes_touches_nothing(ws):
    before = {p.name: p.read_bytes() for p in ws.base.glob("*.yaml")}
    written, issues = ws.save(form_data(ws))
    assert written == [] and issues == []
    assert {p.name: p.read_bytes() for p in ws.base.glob("*.yaml")} == before


def test_save_change_and_reload(ws):
    data = form_data(ws)
    data["project"]["wing"]["root_chord"] = 125
    written, issues = ws.save(data)
    assert issues == [] and written == ["project.yaml"]
    assert load_project(ws.base / "project.yaml").spec.wing.root_chord == 125


def test_settings_keep_only_overrides(ws):
    data = form_data(ws)
    data["settings"]["wing"] = {"rib_pitch_max": 80}
    ws.save(data)
    saved = yaml.safe_load((ws.base / "settings.yaml").read_text(encoding="utf-8"))
    assert saved["wing"] == {"rib_pitch_max": 80}
    assert "aero" not in saved  # стандартне не записується
    del data["settings"]["wing"]  # ↺ — назад до стандартного
    ws.save(data)
    saved = yaml.safe_load((ws.base / "settings.yaml").read_text(encoding="utf-8"))
    assert "wing" not in saved and saved["structure"]["load_factor"] == 3


def test_settings_file_created_when_missing(ws):
    (ws.base / "settings.yaml").unlink()
    data = form_data(ws)
    assert data["settings"] is None
    data["settings"] = {}
    assert ws.save(data) == ([], [])
    assert not (ws.base / "settings.yaml").exists()  # нічого перевизначати — файлу немає
    data["settings"] = {"structure": {"load_factor": 4}}
    written, _ = ws.save(data)
    assert written == ["settings.yaml"]
    assert load_project(ws.base / "project.yaml").settings.structure.load_factor == 4


def test_invalid_data_is_not_written(ws):
    before = (ws.base / "project.yaml").read_bytes()
    data = form_data(ws)
    data["project"]["span"] = 900
    written, issues = ws.save(data)
    assert written == [] and any("розмах" in i["message"] for i in issues)
    assert (ws.base / "project.yaml").read_bytes() == before
