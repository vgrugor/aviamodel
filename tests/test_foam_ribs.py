import math
from pathlib import Path

import pytest
import yaml
from foam_support import make_foam_project
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.config.models import WingConstruction
from avia.geometry import StationKind, build_wing
from avia.parts2d import build_rib_parts
from avia.parts2d.foam_ribs import web_slot_bounds


def build(d: Path, airfoil: str = "naca2412"):
    p = make_foam_project(d)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["root_airfoil"] = airfoil
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    return project, wing, build_rib_parts(project, wing)


@pytest.fixture
def foam(example_dir):
    return build(example_dir)


def test_foam_geometry_has_no_strips_and_double_break_rib(foam):
    _, wing, ribs = foam
    assert wing.construction is WingConstruction.foam_wrap
    assert wing.members == () and wing.braces == ()
    brk = next(s for s in wing.stations if s.kind is StationKind.brk)
    assert brk.quantity == 4  # подвійна × дві половини
    assert next(r for r in ribs if r.id == brk.id).quantity == 4


def test_rib_inside_skin_everywhere(foam):
    project, wing, ribs = foam
    t = project.materials["xps-3"].thickness.measured
    for st, rib in zip(wing.stations, ribs, strict=True):
        prof = Polygon(st.airfoil.loop() * st.chord).buffer(0)
        prof = affinity.scale(prof, 1.0, st.v_scale, origin=(0, 0))
        # кожна точка нервюри не ближче (≈) товщини обшивки до зовнішнього контуру
        d = min(prof.exterior.distance(Point(xy)) for xy in rib.outline.exterior.coords)
        assert d >= t * min(1.0, st.v_scale) - 0.05, st.id


def test_rib_ends_before_te_glue_and_front_cut(foam):
    project, wing, ribs = foam
    fs = project.settings.foam
    for st, rib in zip(wing.stations, ribs, strict=True):
        minx, _, maxx, _ = rib.outline.bounds
        assert maxx <= st.chord - fs.te_glue_width + 1e-6
        front = rib.outline.intersection(LineString([(minx + 0.01, -50), (minx + 0.01, 50)]))
        assert front.length >= fs.rib_min_height - 0.1


def test_web_slot_top_to_middle(foam):
    project, wing, ribs = foam
    web_t = project.materials["xps-4.5"].thickness.measured
    st, rib = wing.stations[3], ribs[3]
    u = wing.spar_position * st.chord
    from avia.parts2d.foam_ribs import foam_rib_body

    body, _ = foam_rib_body(project, wing, st)
    lo, mid, hi = web_slot_bounds(body, u)
    # проріз: над серединою на ширині стінки матеріалу немає, під серединою — є
    assert not rib.outline.contains(Point(u, 0.5 * (mid + hi)))
    assert rib.outline.contains(Point(u, 0.5 * (lo + mid)))
    cut = LineString([(u - 10, 0.5 * (mid + hi)), (u + 10, 0.5 * (mid + hi))]).difference(
        rib.outline
    )
    gap = max(getattr(cut, "geoms", [cut]), key=lambda g: abs(g.centroid.x - u))
    widths = [
        g.length
        for g in getattr(cut, "geoms", [cut])
        if g.bounds[0] > u - 5 and g.bounds[2] < u + 5
    ]
    assert widths == [pytest.approx(web_t, abs=1e-6)]
    assert gap is not None


def test_no_jig_tabs(foam):
    project, wing, ribs = foam
    for st, rib in zip(wing.stations, ribs, strict=True):
        prof = Polygon(st.airfoil.loop() * st.chord).buffer(0)
        assert rib.outline.bounds[1] >= prof.bounds[1] * st.v_scale  # нічого нижче профілю


def test_thin_airfoil_drops_rib_with_warning(example_dir):
    project, wing, ribs = build(example_dir, "ag35")
    missing = [r for r in ribs if r.quantity == 0]
    assert missing and "не вміщується" in missing[0].warnings[0]
    assert any("сходяться" in w for w in ribs[0].warnings)


def test_built_up_unchanged(example_dir):
    project = load_project(example_dir / "project.yaml")
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    assert wing.construction is WingConstruction.built_up and wing.members
    assert math.isclose(wing.spar_position, project.settings.wing.spar_position)
