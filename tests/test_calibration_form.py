"""Калібрування у формі інтерфейсу: перевірка й збереження (задача calibration-ui/02)."""

import json
import shutil
from pathlib import Path

import pytest
import yaml

from avia.config import ConfigError, load_project, validate_data
from avia.ui.server import Workspace

ROOT = Path(__file__).parent.parent


@pytest.fixture
def ws(tmp_path):
    dst = tmp_path / "free800"
    shutil.copytree(ROOT / "examples/free800", dst, ignore=shutil.ignore_patterns("out"))
    return Workspace(dst)


def form(ws):
    data = json.loads(json.dumps(ws.project_data()["data"]))
    data["calibration"] = data["calibration"] or {}
    return data


def test_no_calibration_file_until_data(ws):
    data = form(ws)
    assert ws.save(data) == ([], [])
    assert not (ws.base / "calibration.yaml").exists()
    data["calibration"] = {"model": {"mass": 55, "ballast": 5}}
    written, issues = ws.save(data)
    assert issues == [] and written == ["calibration.yaml"]
    assert load_project(ws.base / "project.yaml").calibration.model.mass == 55


def test_example_calibration_keeps_comments(ws):
    text = (ROOT / "examples/glider/calibration.example.yaml").read_text(encoding="utf-8")
    text = text.replace("balsa-2", "xps-3").replace("ply-3", "xps-4.5").replace("balsa-3", "xps-3")
    (ws.base / "calibration.yaml").write_text(text, encoding="utf-8")
    data = form(ws)
    assert data["calibration"]["comb"][0]["material"] == "xps-3"
    data["calibration"]["flight"]["cg_x"] = 62
    written, issues = ws.save(data)
    assert issues == [] and written == ["calibration.yaml"]
    out = (ws.base / "calibration.yaml").read_text(encoding="utf-8")
    assert "# ЦТ після підгонки польотами" in out and "cg_x: 62" in out
    assert yaml.safe_load(out)["flight"]["cg_x"] == 62


@pytest.mark.parametrize("stage", ["comb", "beam_tests"])
def test_unknown_material_is_reported(ws, stage):
    data = form(ws)
    item = {"material": "nope"}
    if stage == "beam_tests":
        item.update(span=200, width=30, load=300)
    data["calibration"] = {stage: [item]}
    issues = validate_data(data)
    assert [(i.file, i.path) for i in issues] == [("calibration", f"{stage}[0].material")]
    # і при завантаженні проєкту — так само
    (ws.base / "calibration.yaml").write_text(yaml.safe_dump(data["calibration"]))
    with pytest.raises(ConfigError, match="nope"):
        load_project(ws.base / "project.yaml")
