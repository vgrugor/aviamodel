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
from avia.parts2d.bend_kit import make_bend_kit
from avia.sizing import run_sizing


def build(d):
    p = make_foam_project(d)
    set_airfoil(d, "naca2412")
    project = load_project(p)
    return project, build_wing(project, AirfoilLibrary.for_project(project))


def test_kit_strip_two_ribs_near_the_edges(example_dir):
    """Смужка foam.bend_strip_width (50 мм) уздовж розмаху, дві копії першої проміжної
    нервюри на foam.bend_rib_inset (10 мм) від країв: пази під виступи (низ і верх) кожної,
    лінія згину й скоси."""
    project, wing = build(example_dir)
    kit = make_bend_kit(project, wing)
    assert kit is not None and len(kit.stations) == 1
    assert [r.id for r in kit.ribs] == [kit.station.id + "a", kit.station.id + "b"]
    a, b = kit.ribs
    assert a.outline.equals(b.outline)
    strip = kit.strip
    assert strip.material == "xps-3" and all(r.material == "xps-4.5" for r in kit.ribs)
    fs = project.settings.foam
    assert (fs.bend_strip_width, fs.bend_rib_inset) == (50.0, 10.0)
    minx, miny, maxx, maxy = strip.outline.bounds
    assert maxx - minx == pytest.approx(fs.bend_strip_width, abs=0.5)
    holes = [Polygon(h) for h in strip.outline.interiors]
    rib_holes = [h for h in holes if h.bounds[3] - h.bounds[1] > h.bounds[2] - h.bounds[0]]
    assert len(rib_holes) == 4  # низ і верх під кожну з двох нервюр
    # низ і верх кожної нервюри — на похилій твірній (звуження): посередині пари — на inset
    xs = sorted(h.centroid.x - minx for h in rib_holes)
    pairs = [0.5 * (xs[0] + xs[1]), 0.5 * (xs[2] + xs[3])]
    inset = fs.bend_rib_inset
    assert pairs == pytest.approx([inset, maxx - minx - inset], abs=0.3)
    # без лінійок біля ЗК: кінці сточуються під склейку — поперечних рисок немає
    ticks = [e for e in strip.engrave if len(e) == 2 and abs(e[0][1] - e[1][1]) < 1e-9]
    assert not ticks
    assert kit.depth_lower == kit.depth_upper == fs.skin_neutral_depth
    assert 0.05 < kit.per_mm_lower < 0.5 and 0.05 < kit.per_mm_upper < 0.5


def test_kit_web_piece_slots_under_both_ribs(example_dir):
    """Шматок стінки — та сама ширина вздовж розмаху, прорізи «у замок» під обидві нервюри
    (на bend_rib_inset від країв смужки), а не на станції посередині."""
    project, wing = build(example_dir)
    kit = make_bend_kit(project, wing)
    web = kit.web
    assert web is not None and web.material == "xps-4.5" and web.outline.is_valid
    y0, _, y1, _ = web.outline.bounds
    y = kit.station.y
    fs = project.settings.foam
    half = 0.5 * fs.bend_strip_width
    # біля кореня стінка закінчується перед кишенею під ключ — шматок може бути коротшим
    assert y - half - 0.01 <= y0 < y - 5.0
    assert y1 == pytest.approx(y + half, abs=0.01)

    def height(at):
        return web.outline.intersection(LineString([(at, -1e3), (at, 1e3)])).length

    full = height(y)  # посередині прорізу немає
    off = half - fs.bend_rib_inset
    assert height(y + off) < 0.7 * full
    if y - off > y0 + 3:
        assert height(y - off) < 0.7 * full


def test_strip_width_is_a_setting(example_dir):
    build(example_dir)
    with (example_dir / "settings.yaml").open("a", encoding="utf-8") as f:
        f.write("foam:\n  bend_strip_width: 70\n")
    project = load_project(example_dir / "project.yaml")
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    kit = make_bend_kit(project, wing)
    b = kit.strip.outline.bounds
    assert b[2] - b[0] == pytest.approx(70.0, abs=0.5)


def test_comb_writes_bend_kit(example_dir):
    build(example_dir)
    assert main(["comb", str(example_dir / "project.yaml")]) == 0
    names = {p.name for p in (example_dir / "out" / "comb").glob("*.dxf")}
    assert "bend-frame-xps-4.5.dxf" in names and "bend-skin-xps-3.dxf" in names


def _calibrated(example_dir, tests):
    (example_dir / "calibration.yaml").write_text(
        yaml.safe_dump({"bend_tests": tests}), encoding="utf-8"
    )
    project = load_project(example_dir / "project.yaml")
    before = run_sizing(project, AirfoilLibrary.for_project(project))
    return calibrate(project, before)


def test_calibration_without_fold_offset_moves_upper_depth_only(example_dir):
    project, wing = build(example_dir)
    kit = make_bend_kit(project, wing)
    new, rep = _calibrated(example_dir, [{"delta": 3.0, "depth": 1.0}])
    fs = new.settings.foam
    assert fs.skin_neutral_depth_lower == pytest.approx(1.0)
    assert fs.skin_neutral_depth_upper == pytest.approx(1.0 + 3.0 * kit.per_mm_upper)
    (adj,) = [a for a in rep.adjustments if a.stage == "bend"]
    assert adj.before == pytest.approx(1.0) and adj.after > 1.0
    # верх не доходить — глибину верху зменшуємо
    new, _ = _calibrated(example_dir, [{"delta": -2.0}])
    assert new.settings.foam.skin_neutral_depth_upper < 1.0


def test_calibration_fold_offset_moves_lower_depth(example_dir):
    """Лінія згину лягла за носок на верх на 1 мм, а кінці розійшлись теж на 1 мм — уся
    зайва довжина в нижній половині: низ глибшає, верх лишається."""
    project, wing = build(example_dir)
    kit = make_bend_kit(project, wing)
    new, rep = _calibrated(
        example_dir, [{"delta": 1.0, "fold_offset": 1.0, "depth_lower": 0.5, "depth_upper": 0.5}]
    )
    fs = new.settings.foam
    assert fs.skin_neutral_depth_upper == pytest.approx(0.5)
    assert fs.skin_neutral_depth_lower > 0.5
    assert len([a for a in rep.adjustments if a.stage == "bend"]) == 2
    # крок — за самою розгорткою: із новою глибиною низу половина коротшає на ~1 мм
    from avia.parts2d.bend_kit import side_lengths

    before = side_lengths(project, wing, kit.station, 0.5, 0.5)[0]
    after = side_lengths(project, wing, kit.station, fs.skin_neutral_depth_lower, 0.5)[0]
    assert before - after == pytest.approx(1.0, abs=0.1)


def test_strip_label_shows_both_depths_only_when_they_differ():
    from avia.parts2d.bend_kit import depth_label

    assert depth_label(0.8, 0.8) == "D0.80"
    assert depth_label(1.0, 0.35) == "D1.00/0.35"
