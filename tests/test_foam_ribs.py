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
from avia.parts2d.foam_ribs import tab_range, web_slot_bounds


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
    root = next(s for s in wing.stations if s.kind is StationKind.root)
    assert root.quantity == 2  # подвійна: по нервюрі під кожну половину обшивки
    assert next(r for r in ribs if r.id == brk.id).quantity == 4


def test_rib_inside_skin_everywhere(foam):
    project, wing, ribs = foam
    t = project.materials["xps-3"].thickness.measured
    for st, rib in zip(wing.stations, ribs, strict=True):
        prof = Polygon(st.airfoil.loop() * st.chord).buffer(0)
        prof = affinity.scale(prof, 1.0, st.v_scale, origin=(0, 0))
        # кожна точка нервюри (крім виступів у пази) не ближче (≈) товщини обшивки до
        # зовнішнього контуру
        r = tab_range(project, wing, st)
        pts = [
            xy
            for xy in rib.outline.exterior.coords
            if r is None or not (r[0] - 1e-6 <= xy[0] <= r[1] + 1e-6)
        ]
        d = min(prof.exterior.distance(Point(xy)) for xy in pts)
        assert d >= t * min(1.0, st.v_scale) - 0.05, st.id


def test_rib_ends_before_te_glue_and_reaches_nose(foam):
    project, wing, ribs = foam
    fs = project.settings.foam
    skin = project.materials["xps-3"].thickness.measured
    for st, rib in zip(wing.stations, ribs, strict=True):
        minx, _, maxx, _ = rib.outline.bounds
        assert maxx <= st.chord - fs.te_glue_width + 1e-6
        # носок не зрізано: нервюра починається там, де внутрішня поверхня обшивки
        inner = Polygon(st.airfoil.loop() * st.chord).buffer(0).buffer(-skin)
        assert minx == pytest.approx(inner.bounds[0], abs=0.05), st.id
        front = rib.outline.intersection(LineString([(minx + 0.5, -50), (minx + 0.5, 50)]))
        assert front.length < fs.rib_min_height


def test_rib_nose_min_height_trims_nose(example_dir):
    p = make_foam_project(example_dir)
    s = example_dir / "settings.yaml"
    data = yaml.safe_load(s.read_text(encoding="utf-8")) if s.exists() else {}
    data.setdefault("foam", {})["rib_nose_min_height"] = 3
    s.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["wing"]["root_airfoil"] = "naca2412"
    p.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    rib = build_rib_parts(project, wing)[0]
    minx = rib.outline.bounds[0]
    front = rib.outline.intersection(LineString([(minx + 0.01, -50), (minx + 0.01, 50)]))
    assert minx > 5 and front.length >= 3 - 0.1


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


def test_built_up_unchanged(example_dir):
    project = load_project(example_dir / "project.yaml")
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    assert wing.construction is WingConstruction.built_up and wing.members
    assert math.isclose(wing.spar_position, project.settings.wing.spar_position)


def _tail_height(rib, dx: float) -> float:
    maxx = rib.outline.bounds[2]
    cut = rib.outline.intersection(LineString([(maxx - dx, -50), (maxx - dx, 50)]))
    return cut.length


def test_rib_tail_kept_to_where_skins_meet_by_default(foam):
    project, wing, ribs = foam
    skin = project.materials["xps-3"].thickness.measured
    st, rib = wing.stations[0], ribs[0]
    # обшивки сходяться там, де товщина профілю = 2 обшивки; нервюра йде майже до цього місця
    th = st.airfoil.thickness() * st.chord
    meet = st.chord * st.airfoil.x[(th < 2 * skin) & (st.airfoil.x > 0.3)].min()
    assert rib.outline.bounds[2] > meet - 3
    assert _tail_height(rib, 1.0) < project.settings.foam.rib_min_height


def test_rib_tail_min_height_trims_thin_tail(example_dir):
    p = make_foam_project(example_dir)
    s = example_dir / "settings.yaml"
    data = yaml.safe_load(s.read_text(encoding="utf-8")) if s.exists() else {}
    data.setdefault("foam", {})["rib_tail_min_height"] = 3
    s.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["wing"]["root_airfoil"] = "naca2412"
    p.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    rib = build_rib_parts(project, wing)[0]
    assert _tail_height(rib, 0.05) >= 3 - 0.1


def test_tabs_on_fill_ribs_only_flush_with_surface(foam):
    project, wing, ribs = foam
    fs = project.settings.foam
    for st, rib in zip(wing.stations, ribs, strict=True):
        r = tab_range(project, wing, st)
        if st.kind is not StationKind.fill:
            assert r is None, st.id
            continue
        assert r is not None
        assert r[1] - r[0] == pytest.approx(fs.rib_tab_length)
        assert r[0] > wing.spar_position * st.chord + 3  # позаду стінки, не над прорізом
        prof = Polygon(st.airfoil.loop() * st.chord).buffer(0)
        prof = affinity.scale(prof, 1.0, st.v_scale, origin=(0, 0))
        uc = 0.5 * (r[0] + r[1])
        col = LineString([(uc, -100), (uc, 100)])
        # на виступі нервюра — на всю висоту профілю (урівень з поверхнею)
        assert rib.outline.intersection(col).length == pytest.approx(
            prof.intersection(col).length, abs=0.05
        )
        # поруч із виступом — під обшивкою
        beside = LineString([(r[1] + 2, -100), (r[1] + 2, 100)])
        assert rib.outline.intersection(beside).length < prof.intersection(beside).length - 5


def test_tab_length_zero_disables_tabs(example_dir):
    make_foam_project(example_dir)
    s = example_dir / "settings.yaml"
    data = yaml.safe_load(s.read_text(encoding="utf-8")) if s.exists() else {}
    data.setdefault("foam", {})["rib_tab_length"] = 0
    s.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(example_dir / "project.yaml")
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    assert all(tab_range(project, wing, st) is None for st in wing.stations)
