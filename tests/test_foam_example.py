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

    with (out / "bom.csv").open(encoding="utf-8") as f:
        placed = {row[1] for row in csv.reader(f) if row and row[0] == "деталі"}
    # обгортальні обшивки й борти — дзеркальні пари (скотч з одного боку листа)
    for pid in ("W1-SKIN-R", "W1-SKIN-L", "W2-SKIN-R", "W2-SKIN-L", "F-SIDE", "F-SIDE-L"):
        assert pid in placed, pid
    assert any(p.startswith("W-WEB") for p in placed)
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
