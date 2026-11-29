"""Дані для порівняння «прогноз / факт» в out/ (задача calibration-ui/01)."""

import csv
import json
import shutil
from pathlib import Path

import pytest

from avia.cli import main

ROOT = Path(__file__).parent.parent
CALIBRATION = """\
comb:
  - material: xps-3
    best_clearance: 0.1
    tab_width: 9.9
beam_tests:
  - {material: xps-3, span: 200, width: 30, load: 300}
weighed:
  - parts: ["W-R01", "W-R02"]
    count: 4
    mass: 0.5
assemblies:
  - {name: крило, groups: [wing], mass: 25}
model: {mass: 55, ballast: 5, cg_x: 40}
flight: {cg_x: 41}
"""


def run(tmp_path, calibration=None):
    dst = tmp_path / "free800"
    shutil.copytree(ROOT / "examples/free800", dst, ignore=shutil.ignore_patterns("out"))
    if calibration:
        (dst / "calibration.yaml").write_text(calibration, encoding="utf-8")
    main(["design", str(dst / "project.yaml")])
    out = dst / "out"
    load = lambda n: json.loads((out / n).read_text(encoding="utf-8"))  # noqa: E731
    return out, load("parts.json"), load("summary.json")


def _base(pid: str) -> str:
    pid = pid.removesuffix("-L") if pid.endswith("-L") and "." in pid else pid
    return pid.split(".")[0]


def test_parts_cover_bom_and_masses(tmp_path):
    out, parts, summary = run(tmp_path)
    ids = {p["id"] for p in parts["parts"]}
    with (out / "bom.csv").open(encoding="utf-8") as f:
        bom = {r[1] for r in csv.reader(f) if r and r[0] == "деталі"}
    for pid in bom:
        assert pid in ids or _base(pid) in ids, pid
    for p in parts["parts"]:
        assert p["mass"] > 0 and p["quantity"] >= 1
        assert p["group"] in ("wing", "fuselage", "tail")
    assert set(parts["assemblies"]) == {"wing", "fuselage", "tail"}
    assert parts["assemblies"]["wing"] > 0
    # без калібрування — порожньо
    assert summary["calibration"] == {"comparisons": [], "adjustments": [], "notes": []}


def test_calibration_results_by_stage(tmp_path):
    _, parts, summary = run(tmp_path, CALIBRATION)
    cal = summary["calibration"]
    stages = {c["stage"] for c in cal["comparisons"]}
    assert stages == {"comb", "beam", "weighed", "assemblies", "model", "flight"}
    assert {a["stage"] for a in cal["adjustments"]} == stages
    by_item = {c["item"]: c for c in cal["comparisons"]}
    # прогноз зважених деталей = parts.json (усі копії)
    w = by_item["деталі W-R01, W-R02 ×4"]
    expected = sum(
        p["mass"] * p["quantity"] for p in parts["parts"] if p["id"] in ("W-R01", "W-R02")
    )
    assert w["predicted"] == pytest.approx(expected) and w["measured"] == 0.5
    assert w["error"] == pytest.approx((expected - 0.5) / 0.5)
    # прогноз вузла = parts.json
    assert by_item["вузол «крило» (без обтяжки)"]["predicted"] == pytest.approx(
        parts["assemblies"]["wing"]
    )
    dens = next(a for a in cal["adjustments"] if "густина" in a["parameter"])
    assert dens["stage"] == "weighed" and dens["after"] != dens["before"]
