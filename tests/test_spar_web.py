from pathlib import Path

import pytest
import yaml
from foam_support import make_foam_project
from shapely.geometry import Point
from shapely.ops import unary_union

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import StationKind, build_wing
from avia.nesting import usable_sheet
from avia.parts2d.spar_web import Z_STEP, build_spar_web_parts, web_profile


def build(d: Path, settings: str | None = None):
    p = make_foam_project(d)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["root_airfoil"] = "naca2412"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    if settings:
        (d / "settings.yaml").write_text(settings, encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    return project, wing, build_spar_web_parts(project, wing)


@pytest.fixture
def webs(example_dir):
    return build(example_dir)


def test_web_spans_tip_to_tip_in_pieces(webs):
    project, wing, parts = webs
    whole = unary_union([p.outline for p in parts])
    minx, _, maxx, _ = whole.bounds
    assert minx == pytest.approx(-wing.half_span, abs=1) and maxx == pytest.approx(
        wing.half_span, abs=1
    )
    assert sum(p.outline.area for p in parts) == pytest.approx(
        whole.area, rel=1e-6
    )  # без перекриття
    assert len(parts) >= 2
    assert all(p.quantity == 1 and p.material == "xps-4.5" for p in parts)


def test_pieces_fit_laser_zone(webs):
    project, wing, parts = webs
    w, h = usable_sheet(project.materials["xps-4.5"], project.spec.laser.bed)
    for p in parts:
        minx, miny, maxx, maxy = p.outline.bounds
        assert min(maxx - minx, maxy - miny) <= h and max(maxx - minx, maxy - miny) <= w


def test_joints_away_from_skin_joints_and_ribs(webs):
    project, wing, parts = webs
    offset = project.settings.foam.spar_joint_offset
    skin_joints = [0.0] + [s.y for s in wing.stations if s.kind is StationKind.brk]
    skin_joints += [-y for y in skin_joints]
    rib_ys = [s.y for s in wing.stations] + [-s.y for s in wing.stations]
    ordered = sorted(parts, key=lambda p: p.outline.bounds[0])
    for a, b in zip(ordered, ordered[1:], strict=False):
        seam = a.outline.intersection(b.outline)  # дотик уздовж Z-лінії
        yj = seam.centroid.x
        assert all(abs(yj - j) >= offset for j in skin_joints)
        assert all(abs(yj - r) > Z_STEP / 2 for r in rib_ys)
        assert seam.length > 0  # частини стикаються (Z-лінія)


def test_interlock_slots_complement_ribs(webs):
    project, wing, parts = webs
    whole = unary_union([p.outline for p in parts])
    for _st, y, lo, mid, hi, ylo, yhi, _en in web_profile(project, wing):
        if y > wing.half_span - 5:
            continue  # законцівка — край стінки
        # уздовж нервюри (на вусі вона нахилена): нижче середини — проріз, вище — стінка є
        assert not whole.contains(Point(0.5 * (ylo + y), 0.5 * (lo + mid)))
        assert whole.contains(Point(0.5 * (y + yhi), 0.5 * (mid + hi)))


def test_break_slot_is_double_width(webs):
    project, wing, parts = webs
    whole = unary_union([p.outline for p in parts])
    t = project.materials["xps-4.5"].thickness.measured
    brk = next(row for row in web_profile(project, wing) if row[0].kind is StationKind.brk)
    _, y, lo, mid, _, ylo, _, _ = brk
    z = 0.5 * (lo + mid)
    yc = 0.5 * (ylo + y)
    assert not whole.contains(Point(yc + 0.9 * t, z))  # подвійна нервюра: проріз ширший за t
    root = web_profile(project, wing)[0]
    assert whole.contains(Point(root[1] + 0.6 * t + 1, 0.5 * (root[2] + root[3])))


def test_impossible_split_reports(example_dir):
    with pytest.raises(ValueError, match="неможливо поділити"):
        build(example_dir, "foam:\n  spar_joint_offset: 400\n")
