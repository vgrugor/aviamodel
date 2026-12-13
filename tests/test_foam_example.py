"""Наскрізний прогін прикладу foam800 (крило foam_wrap з XPS-підкладки, ADR-0008)."""

import csv
import html
import shutil
from pathlib import Path

import pytest

from avia.airfoil.xfoil import XfoilNotFound, find_xfoil
from avia.cli import main

FOAM800 = Path(__file__).parent.parent / "examples" / "foam800"


@pytest.fixture
def foam_dir(tmp_path: Path) -> Path:
    dst = tmp_path / "foam800"
    shutil.copytree(FOAM800, dst, ignore=shutil.ignore_patterns("out"))
    return dst


def test_foam800_parts_and_report(foam_dir):
    """Герметично (підробний XFOIL): деталі й звіт; критерії тут не перевіряються —
    підробна поляра зсуває нейтральну точку."""
    main(["design", str(foam_dir / "project.yaml")])
    out = foam_dir / "out"
    page = html.unescape((out / "report.html").read_text(encoding="utf-8"))
    assert "Крило з XPS (foam_wrap)" in page
    assert "наближена оцінка" in page
    assert "Фюзеляж з XPS" in page and "F-SIDE…-R — <b>правий</b>" in page

    with (out / "bom.csv").open(encoding="utf-8") as f:
        placed = {row[1] for row in csv.reader(f) if row and row[0] == "деталі"}
    # обгортальні обшивки й борти — дзеркальні пари (скотч з одного боку листа)
    for pid in ("W1-SKIN-R", "W1-SKIN-L", "W2-SKIN-R", "W2-SKIN-L", "F-SIDE-R", "F-SIDE-L"):
        assert pid in placed, pid
    assert any("-WEB-" in p for p in placed)
    assert "W-KEY0" in placed  # ключ стику (modular-wing)
    assert "Стики панелей (ключі)" in page and "зминання кишені" in page
    assert "Склеювання модулів" in page and "Висота кінця" in page
    assert "Фіксатор крила W-LOC" in page and "W-LOC" in placed
    assert "Розгортка враховує згин" in page
    import json

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["joint_lifts"] and summary["joint_lifts"][0]["le"] > 0
    # покупні кабанчики й рамка серво — власних деталей немає
    assert not any(p.startswith(("T-HORN", "F-SERVO")) for p in placed)


@pytest.mark.xfoil
def test_foam800_passes_with_real_xfoil(foam_dir):
    try:
        find_xfoil()
    except XfoilNotFound:
        pytest.skip("XFOIL не встановлено")
    assert main(["design", str(foam_dir / "project.yaml")]) == 0
    page = html.unescape((foam_dir / "out" / "report.html").read_text(encoding="utf-8"))
    assert "✅ Модель проходить усі критерії" in page
    assert "колізій немає" in page


FREE800 = Path(__file__).parent.parent / "examples" / "free800"


@pytest.fixture
def free_dir(tmp_path: Path) -> Path:
    dst = tmp_path / "free800"
    shutil.copytree(FREE800, dst, ignore=shutil.ignore_patterns("out"))
    return dst


def test_free800_parts_and_report(free_dir, capsys):
    """Герметично: без керування — лише деталі з XPS, картка «Вільний політ», баласт у носі."""
    main(["design", str(free_dir / "project.yaml")])
    out = free_dir / "out"
    assert "ніс:" in capsys.readouterr().out
    page = html.unescape((out / "report.html").read_text(encoding="utf-8"))
    assert "Вільний політ (без керування)" in page
    assert "Баласт" in page and "пластилін" in page
    assert "Тяги:" not in page and "кабанчик" not in page.lower()

    with (out / "bom.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    placed = {r[1] for r in rows if r and r[0] == "деталі"}
    assert {"T-STAB", "T-FIN", "W1-SKIN-R", "F-SIDE.1-R", "F-SIDE.1-L"} <= placed
    assert not any(p.startswith(("T-ELEV", "T-RUDDER", "T-HORN", "F-SERVO")) for p in placed)
    assert not [r for r in rows if r and r[0] in ("компоненти", "заготовки")]


@pytest.mark.xfoil
def test_free800_passes_with_real_xfoil(free_dir):
    try:
        find_xfoil()
    except XfoilNotFound:
        pytest.skip("XFOIL не встановлено")
    assert main(["design", str(free_dir / "project.yaml")]) == 0
    page = html.unescape((free_dir / "out" / "report.html").read_text(encoding="utf-8"))
    assert "✅ Модель проходить усі критерії" in page
    assert "колізій немає" in page
