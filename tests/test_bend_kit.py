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
from avia.parts2d.bend_kit import RULER, STRIP_MARGIN, make_bend_kit
from avia.sizing import run_sizing


def build(d):
    p = make_foam_project(d)
    set_airfoil(d, "naca2412")
    project = load_project(p)
    return project, build_wing(project, AirfoilLibrary.for_project(project))


def test_kit_strip_spans_two_ribs_with_web_slots_fold_and_rulers(example_dir):
    project, wing = build(example_dir)
    kit = make_bend_kit(project, wing)
    assert kit is not None and len(kit.stations) == 2
    assert [r.id for r in kit.ribs] == [st.id for st in kit.stations]
    strip = kit.strip
    assert strip.material == "xps-3" and all(r.material == "xps-4.5" for r in kit.ribs)
    minx, miny, maxx, maxy = strip.outline.bounds
    # смужка — від нервюри до нервюри із запасом за кожною: гнеться як лист, не як балка
    pitch = abs(kit.stations[1].y - kit.stations[0].y)
    assert maxx - minx == pytest.approx(pitch + 2 * STRIP_MARGIN, abs=1.5)
    holes = [Polygon(h) for h in strip.outline.interiors]
    rib_holes = [h for h in holes if h.bounds[3] - h.bounds[1] > h.bounds[2] - h.bounds[0]]
    web_holes = [h for h in holes if h not in rib_holes]
    assert len(rib_holes) == 4  # низ і верх під кожну з двох нервюр
    assert len(web_holes) == 2  # низ і верх під виступ стінки між ними
    # лінія згину між пазами; риски лінійок — по RULER на кожному кінці
    ticks = [e for e in strip.engrave if len(e) == 2 and abs(e[0][1] - e[1][1]) < 1e-9]
    assert len(ticks) >= 2 * RULER
    assert kit.depth == project.settings.foam.skin_neutral_depth
    assert 0.05 < kit.per_mm < 0.2


def test_kit_web_piece_matches_strip(example_dir):
    """Шматок стінки — та сама довжина вздовж розмаху, прорізи «у замок» під обидві нервюри,
    виступи — під пази смужки."""
    project, wing = build(example_dir)
    kit = make_bend_kit(project, wing)
    web = kit.web
    assert web is not None and web.material == "xps-4.5" and web.outline.is_valid
    y0, _, y1, _ = web.outline.bounds
    ys = sorted(st.y for st in kit.stations)
    assert y0 == pytest.approx(ys[0] - STRIP_MARGIN, abs=0.01)
    assert y1 == pytest.approx(ys[1] + STRIP_MARGIN, abs=0.01)
    sx0, _, sx1, _ = kit.strip.outline.bounds
    assert y1 - y0 == pytest.approx(sx1 - sx0, abs=1.5)
    # прорізи під нервюри: по вертикалі над кожною станцією стінка розрізана зверху
    for y in ys:
        col = web.outline.intersection(LineString([(y, -1e3), (y, 1e3)]))
        full = web.outline.intersection(LineString([(y + 8, -1e3), (y + 8, 1e3)]))
        assert col.length < 0.7 * full.length


def test_comb_writes_bend_kit(example_dir):
    build(example_dir)
    assert main(["comb", str(example_dir / "project.yaml")]) == 0
    names = {p.name for p in (example_dir / "out" / "comb").glob("*.dxf")}
    assert "bend-frame-xps-4.5.dxf" in names and "bend-skin-xps-3.dxf" in names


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
