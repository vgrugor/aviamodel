"""Розкладка за групами складання й розмір заготовки (задача grouped-nesting/02)."""

import csv
import shutil
from pathlib import Path

import ezdxf
import pytest

from avia.cli import main

ROOT = Path(__file__).parent.parent


def run(tmp_path, example="free800", group_by=None):
    dst = tmp_path / example
    shutil.copytree(ROOT / "examples" / example, dst, ignore=shutil.ignore_patterns("out"))
    if group_by:
        s = dst / "settings.yaml"
        text = s.read_text(encoding="utf-8") if s.exists() else ""
        s.write_text(text + f"\nnesting:\n  group_by: {group_by}\n", encoding="utf-8")
    main(["design", str(dst / "project.yaml")])
    with (dst / "out/bom.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return dst / "out", rows


def test_foam_auto_groups_each_on_own_sheets(tmp_path):
    out, rows = run(tmp_path)
    assert rows[0][-1] == "група"
    dxf = [r for r in rows if r[0] == "dxf"]
    groups = {r[6] for r in dxf}
    assert groups == {"W1-R", "W1-L", "W2-R", "W2-L", "T", "F"}
    files = sorted(p.name for p in (out / "sheets").glob("*.dxf"))
    assert files == sorted(r[1] for r in dxf)
    for r in dxf:
        assert r[1].startswith(r[6] + "-")  # назва файлу починається з групи
    # деталі групи — лише в DXF своєї групи
    for r in rows:
        if r[0] == "деталі":
            assert all(name.startswith(r[6] + "-") for name in r[5].split(", ")), r
    parts = {(r[1], r[6]) for r in rows if r[0] == "деталі"}
    assert ("W1-SKIN-R", "W1-R") in parts and ("T-STAB", "T") in parts
    assert ("W-R00T", "W1-R") in parts and ("W-R00T", "W1-L") in parts
    assert ("W-KEY0", "W1-R") in parts


def test_blank_covers_parts_within_zone(tmp_path):
    out, rows = run(tmp_path)
    bed = 600, 400  # free800: laser.bed
    for r in rows:
        if r[0] != "dxf":
            continue
        bw, bh = (float(v) for v in r[4].split("×"))
        assert 0 < bw <= bed[0] + 0.5 and 0 < bh <= bed[1] + 0.5
        doc = ezdxf.readfile(out / "sheets" / r[1])
        cuts = [e for e in doc.modelspace() if e.dxf.layer.startswith("CUT")]
        xs = [p[0] for e in cuts for p in e.get_points("xy")]
        ys = [p[1] for e in cuts for p in e.get_points("xy")]
        assert max(xs) <= bw + 0.5 and max(ys) <= bh + 0.5, r[1]


@pytest.mark.parametrize("example,group_by", [("glider", None), ("free800", "none")])
def test_without_grouping_as_before(tmp_path, example, group_by):
    out, rows = run(tmp_path, example, group_by)
    dxf = [r for r in rows if r[0] == "dxf"]
    assert dxf and all(r[6] == "" for r in dxf)
    for p in (out / "sheets").glob("*.dxf"):
        assert p.name.split("-")[0] in {"balsa", "ply", "xps"}  # без префікса групи


def test_groups_in_report_json_and_console(tmp_path, capsys):
    import html
    import json

    out, _ = run(tmp_path)
    text = capsys.readouterr().out
    assert "6 груп складання" in text and "W1-R (крило, панель 1, права половина)" in text
    sheets = json.loads((out / "sheets.json").read_text(encoding="utf-8"))
    assert {s["group"] for s in sheets} == {"W1-R", "W1-L", "W2-R", "W2-L", "T", "F"}
    skin = next(s for s in sheets if s["parts"] == ["W1-SKIN-R"])
    assert skin["title"] == "Крило, панель 1, права половина" and skin["blank"][0] > 100
    page = html.unescape((out / "report.html").read_text(encoding="utf-8"))
    assert "Розкладка за групами складання" in page
    assert "W1-R — Крило, панель 1, права половина" in page and "Оперення" in page
    assert "Заготовка, мм" in page
