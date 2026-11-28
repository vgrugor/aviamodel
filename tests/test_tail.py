import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import Polygon

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.geometry import build_fuselage, build_tail
from avia.geometry.tail import bevel_width, hinge_clears, horn_arm
from avia.parts2d import build_tail_parts


def setup(example_dir: Path, edit=None):
    p = example_dir / "project.yaml"
    if edit:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        edit(data)
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    af = AirfoilLibrary.for_project(project).get(project.spec.wing.root_airfoil)
    fg = build_fuselage(project, af, 3.0, 1.0)
    tg = build_tail(project, fg)
    return project, fg, tg, {q.id: q for q in build_tail_parts(project, tg)}


@pytest.fixture
def tail(example_dir):
    return setup(example_dir)


def rect_holes(part):
    return [Polygon(r) for r in part.outline.interiors if len(r.coords) == 5]


# ------------------------------------------------------------- кінематика


@pytest.mark.parametrize(("r", "servo", "surf"), [(10, 40, 15), (12, 45, 30), (8, 30, 20)])
def test_horn_arm_gives_requested_throw(r, servo, surf):
    h = horn_arm(r, servo, surf)
    travel = r * math.sin(math.radians(servo))
    assert math.degrees(math.asin(travel / h)) == pytest.approx(surf)


@pytest.mark.parametrize("t", [2.0, 3.0, 5.0])
@pytest.mark.parametrize("throw", [10.0, 20.0, 30.0, 40.0])
def test_bevel_allows_throw(t, throw):
    assert hinge_clears(t, 0.4, bevel_width(t, throw), throw)


def test_square_edge_with_small_gap_collides():
    assert not hinge_clears(3.0, 0.1, 0.0, 30.0)
    # формула скосу точна при зазорі → 0 (і з запасом при більшому зазорі)
    assert not hinge_clears(3.0, 0.01, 0.9 * bevel_width(3.0, 30.0), 30.0)


# ------------------------------------------------------------- деталі


def test_surfaces_split_by_hinge_gap(tail):
    project, _, tg, parts = tail
    gap = project.settings.tail.hinge_gap
    assert parts["T-STAB"].outline.distance(parts["T-ELEV"].outline) == pytest.approx(gap, abs=1e-6)
    assert parts["T-FIN"].outline.distance(parts["T-RUDDER"].outline) == pytest.approx(
        gap, abs=1e-6
    )
    s = project.spec.tail.stabilizer
    assert tg.stab.hinge_x == pytest.approx(s.x_le + 0.7 * s.root_chord)


def test_fin_tab_matches_stab_slot(tail):
    project, _, tg, parts = tail
    (slot,) = rect_holes(parts["T-STAB"])
    minx, miny, maxx, maxy = slot.bounds
    x0, x1 = tg.fin_tab
    assert (minx, maxx) == pytest.approx((x0, x1))
    fin_t = project.materials["balsa-3"].thickness.measured
    assert maxy - miny == pytest.approx(fin_t + project.materials["balsa-3"].laser.fit_clearance)
    # шип кіля — на всю товщину стабілізатора під коренем
    _, fminy, _, _ = parts["T-FIN"].outline.bounds
    assert fminy == pytest.approx(-tg.stab.thickness)


@pytest.mark.parametrize(("surface", "horn"), [("T-ELEV", "T-HORN-E"), ("T-RUDDER", "T-HORN-R")])
def test_horn_tab_matches_slot(tail, surface, horn):
    project, _, tg, parts = tail
    (slot,) = rect_holes(parts[surface])
    minx, miny, maxx, maxy = slot.bounds
    horn_m = project.materials["ply-1.5"]
    surf_m = project.materials["balsa-3"]
    assert maxy - miny == pytest.approx(horn_m.thickness.measured + surf_m.laser.fit_clearance)
    hp = parts[horn]
    # шип кабанчика — смуга нижче b=0
    below = hp.outline.intersection(Polygon([(-50, -10), (50, -10), (50, -0.5), (-50, -0.5)]))
    bminx, _, bmaxx, _ = below.bounds
    assert bmaxx - bminx == pytest.approx(maxx - minx, abs=1e-6)


def test_horn_hole_above_hinge_at_arm(tail):
    project, _, tg, parts = tail
    hp = parts["T-HORN-E"]
    holes = [Polygon(r) for r in hp.outline.interiors]
    centers = sorted(h.centroid.y for h in holes)
    assert centers[-1] == pytest.approx(tg.stab.horn_arm, abs=0.01)
    d = holes[0].bounds[2] - holes[0].bounds[0]
    assert d == pytest.approx(project.settings.tail.horn_hole_diameter, abs=0.05)


def test_rudder_clears_raised_elevator(tail):
    project, _, tg, parts = tail
    ts = project.settings.tail
    tan_e = math.tan(math.radians(ts.elevator_throw_deg))
    rudder = parts["T-RUDDER"].outline
    pts = np.asarray(rudder.exterior.coords)
    aft = pts[pts[:, 0] > tg.stab.hinge_x]
    # кожна точка руля позаду шарніра руля висоти — вище за піднятий руль висоти
    assert np.all(aft[:, 1] >= (aft[:, 0] - tg.stab.hinge_x) * tan_e - 1e-6)


def test_servo_tray_cutouts(tail):
    project, _, tg, parts = tail
    cl = project.settings.servo.cutout_clearance
    comp = project.components["servo-9g"].size
    holes = rect_holes(parts["F-SERVO"])
    assert len(holes) == 2
    for h in holes:
        minx, miny, maxx, maxy = h.bounds
        assert (maxx - minx, maxy - miny) == pytest.approx((comp.x + cl, comp.y + cl))
    assert holes[0].distance(holes[1]) >= project.settings.parts.min_web - 1e-9


def test_pushrods(tail):
    _, fg, tg, _ = tail
    for rod in tg.pushrods:
        assert rod.length == pytest.approx(float(np.linalg.norm(rod.end - rod.start)))
        assert rod.start[0] < 0 < rod.end[0]  # від серво перед крилом до хвоста
    elev = next(r for r in tg.pushrods if r.id == "P-ELEV")
    assert elev.end[2] < tg.stab_z_bottom  # кабанчик руля висоти знизу


def test_thickness_rule_warns_for_big_stab(example_dir):
    _, _, tg, _ = setup(
        example_dir, lambda d: d["tail"]["stabilizer"].update(span=700, tip_chord=100)
    )
    assert any("рекомендовано лист" in w for w in tg.warnings)


def test_clean_example_has_no_tail_warnings(tail):
    _, _, tg, parts = tail
    assert tg.warnings == ()
    assert all(not p.warnings for p in parts.values())


def test_design_reports_tail(example_dir, capsys):
    assert main(["design", str(example_dir / "project.yaml")]) == 0
    out = capsys.readouterr().out
    assert "плече кабанчика" in out and "тяга P-ELEV" in out
    files = {p.stem for p in (example_dir / "out" / "tail").glob("*.dxf")}
    assert {"T-FIN", "T-RUDDER", "T-HORN-E", "T-HORN-R", "F-SERVO"} <= files
