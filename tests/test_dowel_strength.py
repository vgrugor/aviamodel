"""Міцність кріплення паличок під гумки крила (задача dowel-reinforcement/02)."""

import html
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.sizing import assemble
from avia.structure.dowels import check_dowels, dowel_warnings

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def free():
    p = load_project(ROOT / "examples/free800/project.yaml")
    return p, assemble(p, AirfoilLibrary.for_project(p), 5.0, 1.5)


def test_reinforced_dowels_hold_default_tension(free):
    p, asm = free
    checks = check_dowels(p, asm.fuselage, asm.fuselage_parts)
    assert len(checks) == 2
    for c in checks:
        assert [mid for mid, _ in c.layers] == [
            "xps-3",
            "xps-3",
            "xps-4.5",
        ]  # борт, дублер, накладка
        assert c.force == pytest.approx(0.5 * 15 * 1.5)
        # зминання: d · Σt · σ; виривання: 2 · e · Σt · τ (піна)
        assert c.bearing == pytest.approx(5 * c.thickness * 0.25)
        assert c.tearout == pytest.approx(2 * c.edge * c.thickness * 0.20)
        assert c.margin >= 0
    assert dowel_warnings(checks, 15) == []


def test_bare_side_fails_with_advice(free):
    p, asm = free
    fg = replace(asm.fuselage, doubler_x_end=-1e3)  # без дублера
    parts = [q for q in asm.fuselage_parts if not q.id.startswith("F-DWL")]  # без накладок
    checks = check_dowels(p, fg, parts)
    assert all(c.layers == (("xps-3", 3.0),) for c in checks)
    warns = dowel_warnings(checks, 15)
    assert len(warns) == 2 and all("dowel_drop" in w and "скотч" in w for w in warns)


def test_report_and_warnings_in_design(tmp_path, capsys):
    dst = tmp_path / "free800"
    shutil.copytree(ROOT / "examples/free800", dst, ignore=shutil.ignore_patterns("out"))
    main(["design", str(dst / "project.yaml")])
    page = html.unescape((dst / "out/report.html").read_text(encoding="utf-8"))
    assert "Кріплення крила гумками" in page and "смугу скотчу" in page
    assert "паличка під гумки" not in capsys.readouterr().err
    # сильніші гумки — попередження
    s = dst / "settings.yaml"
    s.write_text(s.read_text(encoding="utf-8") + "\nfuselage:\n  band_tension: 40\n")
    main(["design", str(dst / "project.yaml")])
    assert "паличка під гумки x=" in capsys.readouterr().err
