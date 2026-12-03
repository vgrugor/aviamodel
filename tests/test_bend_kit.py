"""Пробний набір згину обшивки й калібрування skin_neutral_depth (skin-unfold)."""

import pytest
import yaml
from foam_support import make_foam_project, set_airfoil
from shapely.geometry import LineString, Polygon

from avia.airfoil import AirfoilLibrary
from avia.calibration import calibrate
from avia.cli import main
from avia.config import load_project
from avia.geometry import build_wing
from avia.parts2d.bend_kit import RULER, STRIP_WIDTH, make_bend_kit
from avia.sizing import run_sizing


def build(d):
    p = make_foam_project(d)
    set_airfoil(d, "naca2412")
    project = load_project(p)
    return project, build_wing(project, AirfoilLibrary.for_project(project))


def test_kit_strip_has_rib_slots_fold_and_rulers(example_dir):
    project, wing = build(example_dir)
    kit = make_bend_kit(project, wing)
    assert kit is not None and kit.rib.id == kit.station.id
    strip = kit.strip
    assert strip.material == "xps-3" and kit.rib.material == "xps-4.5"
    minx, miny, maxx, maxy = strip.outline.bounds
    assert maxx - minx == pytest.approx(STRIP_WIDTH, abs=0.5)
    holes = [Polygon(h) for h in strip.outline.interiors]
    assert len(holes) == 2  # нижній і верхній паз під виступи цієї нервюри
    # лінія згину між пазами; риски лінійок — по RULER на кожному кінці
    ticks = [e for e in strip.engrave if len(e) == 2 and abs(e[0][1] - e[1][1]) < 1e-9]
    assert len(ticks) >= 2 * RULER
    assert kit.depth == project.settings.foam.skin_neutral_depth
    assert 0.05 < kit.per_mm < 0.2


def test_comb_writes_bend_kit(example_dir):
    build(example_dir)
    assert main(["comb", str(example_dir / "project.yaml")]) == 0
    names = {p.name for p in (example_dir / "out" / "comb").glob("*.dxf")}
    assert "bend-rib-xps-4.5.dxf" in names and "bend-skin-xps-3.dxf" in names


def test_calibration_updates_depth(example_dir):
    project, wing = build(example_dir)
    kit = make_bend_kit(project, wing)
    (example_dir / "calibration.yaml").write_text(
        yaml.safe_dump({"bend_tests": [{"delta": 3.0, "depth": 1.0}]}), encoding="utf-8"
    )
    project = load_project(example_dir / "project.yaml")
    before = run_sizing(project, AirfoilLibrary.for_project(project))
    new, rep = calibrate(project, before)
    assert new.settings.foam.skin_neutral_depth == pytest.approx(1.0 + 3.0 * kit.per_mm)
    adj = next(a for a in rep.adjustments if a.stage == "bend")
    assert adj.before == pytest.approx(1.0) and adj.after > 1.0
    # верх не доходить — глибину зменшуємо
    (example_dir / "calibration.yaml").write_text(
        yaml.safe_dump({"bend_tests": [{"delta": -2.0}]}), encoding="utf-8"
    )
    project = load_project(example_dir / "project.yaml")
    new, _ = calibrate(project, before)
    assert new.settings.foam.skin_neutral_depth < 1.0


def test_ruler_starts_at_strip_ends(example_dir):
    project, wing = build(example_dir)
    strip = make_bend_kit(project, wing).strip
    xc = 0.5 * (strip.outline.bounds[0] + strip.outline.bounds[2])
    col = strip.outline.intersection(LineString([(xc, -1e3), (xc, 1e3)]))
    y0, y1 = col.bounds[1], col.bounds[3]
    ys = sorted(e[0][1] for e in strip.engrave if len(e) == 2 and abs(e[0][1] - e[1][1]) < 1e-9)
    assert ys[0] == pytest.approx(y0 + 1.0, abs=0.01)
    assert ys[-1] == pytest.approx(y1 - 1.0, abs=0.01)
