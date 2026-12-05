import math
from pathlib import Path

import pytest
import yaml
from foam_support import make_foam_project
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.config.models import WingConstruction
from avia.geometry import StationKind, build_wing
from avia.parts2d import build_rib_parts
from avia.parts2d.foam_ribs import is_joint_rib, tab_ranges, web_slot_bounds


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


def pairs(wing, ribs):
    """(станція, деталь): нервюри в кишені під ключ розрізані на N (носову) і T (хвостову)."""
    by_id = {s.id: s for s in wing.stations}
    return [(by_id[r.id[:5]], r) for r in ribs]


def _scale(st):
    return 1.0 if is_joint_rib(st) else st.v_scale


def test_foam_geometry_has_no_strips_and_double_break_rib(foam):
    _, wing, ribs = foam
    assert wing.construction is WingConstruction.foam_wrap
    assert wing.members == () and wing.braces == ()
    brk = next(s for s in wing.stations if s.kind is StationKind.brk)
    assert brk.quantity == 4  # подвійна × дві половини
    root = next(s for s in wing.stations if s.kind is StationKind.root)
    assert root.quantity == 2  # подвійна: по нервюрі під кожну половину обшивки
    assert next(r for r in ribs if r.id == brk.id + "T").quantity == 4


def test_rib_inside_skin_everywhere(foam):
    project, wing, ribs = foam
    t = project.materials["xps-3"].thickness.measured
    for st, rib in pairs(wing, ribs):
        prof = Polygon(st.airfoil.loop() * st.chord).buffer(0)
        prof = affinity.scale(prof, 1.0, _scale(st), origin=(0, 0))
        # кожна точка нервюри (крім виступів у пази) не ближче (≈) товщини обшивки до
        # зовнішнього контуру
        rs = tab_ranges(project, wing, st)
        pts = [
            xy
            for xy in rib.outline.exterior.coords
            if not any(r[0] - 1e-6 <= xy[0] <= r[1] + 1e-6 for r in rs)
        ]
        d = min(prof.exterior.distance(Point(xy)) for xy in pts)
        assert d >= t * min(1.0, _scale(st)) - 0.05, rib.id


def test_rib_ends_before_te_glue_and_reaches_nose(foam):
    project, wing, ribs = foam
    fs = project.settings.foam
    skin = project.materials["xps-3"].thickness.measured
    for st, rib in pairs(wing, ribs):
        minx, _, maxx, _ = rib.outline.bounds
        assert maxx <= st.chord - fs.te_glue_width + 1e-6
        if rib.id.endswith("T"):
            continue  # хвостова частина нервюри в кишені — носок у носовій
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
    st = wing.stations[3]
    rib = next(r for r in ribs if r.id == st.id)
    u = wing.spar_position * st.chord
    from avia.parts2d.foam_ribs import foam_rib_body

    body, _ = foam_rib_body(project, wing, st)
    lo, mid, hi = web_slot_bounds(body, u)
    # проріз: під серединою на ширині стінки матеріалу немає, над серединою — є
    assert not rib.outline.contains(Point(u, 0.5 * (lo + mid)))
    assert rib.outline.contains(Point(u, 0.5 * (mid + hi)))
    cut = LineString([(u - 10, 0.5 * (lo + mid)), (u + 10, 0.5 * (lo + mid))]).difference(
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
    for st, rib in pairs(wing, ribs):
        prof = Polygon(st.airfoil.loop() * st.chord).buffer(0)
        assert rib.outline.bounds[1] >= prof.bounds[1] * _scale(st) - 1e-6  # нічого нижче профілю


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
    st = wing.stations[0]
    rib = next(r for r in ribs if r.id == st.id + "T")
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


def test_tabs_flush_with_surface(foam):
    """Проміжні нервюри — виступ позаду стінки; торцеві (у кишені під ключ) розрізані на
    носову й хвостову частини — по виступу на кожну; законцівка — без виступів. Виступ —
    на всю висоту профілю (урівень з поверхнею)."""
    from avia.parts2d.spar_web import in_pocket

    project, wing, ribs = foam
    fs = project.settings.foam
    for st, rib in pairs(wing, ribs):
        rs = tab_ranges(project, wing, st)
        us = wing.spar_position * st.chord
        if st.kind is StationKind.tip:
            assert rs == []
            continue
        if in_pocket(project, wing, st):
            assert len(rs) == 2 and rs[0][1] < us < rs[1][0]
            mine = [r for r in rs if (r[1] < us) == rib.id.endswith("N")]
        else:
            assert len(rs) == 1 and rs[0][0] > us + 3  # позаду стінки, не над прорізом
            mine = rs
        for r in mine:
            assert r[1] - r[0] == pytest.approx(fs.rib_tab_length)
            prof = Polygon(st.airfoil.loop() * st.chord).buffer(0)
            prof = affinity.scale(prof, 1.0, _scale(st), origin=(0, 0))
            uc = 0.5 * (r[0] + r[1])
            col = LineString([(uc, -100), (uc, 100)])
            assert rib.outline.intersection(col).length == pytest.approx(
                prof.intersection(col).length, abs=0.05
            ), rib.id
            beside = LineString([(r[1] + 2, -100), (r[1] + 2, 100)])
            assert rib.outline.intersection(beside).length < prof.intersection(beside).length - 5


def test_pocket_ribs_split_by_key(foam):
    """Ключ на всю висоту проходить крізь торцеву нервюру — вона з двох частин, між ними
    проміжок на товщину ключа (кореневий — подвійний)."""
    project, wing, ribs = foam
    t = project.materials["xps-4.5"].thickness.measured
    by_id = {r.id: r for r in ribs}
    for st in wing.stations:
        if not is_joint_rib(st):
            continue
        n, tl = by_id[st.id + "N"], by_id[st.id + "T"]
        gap = tl.outline.bounds[0] - n.outline.bounds[2]
        us = wing.spar_position * st.chord
        assert n.outline.bounds[2] < us < tl.outline.bounds[0]
        assert gap == pytest.approx(2 * t, abs=0.05)  # ключ — два шари
        assert n.quantity == tl.quantity == st.quantity


def test_tab_length_zero_disables_tabs(example_dir):
    make_foam_project(example_dir)
    s = example_dir / "settings.yaml"
    data = yaml.safe_load(s.read_text(encoding="utf-8")) if s.exists() else {}
    data.setdefault("foam", {})["rib_tab_length"] = 0
    s.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(example_dir / "project.yaml")
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    assert all(tab_ranges(project, wing, st) == [] for st in wing.stations)


def test_lower_tab_shorter_than_upper(foam):
    """Нижній виступ коротший за верхній на rib_tab_lower_shorter (центр той самий) — низ
    нервюри не сплутати з верхом на збиранні."""
    from avia.parts2d.foam_ribs import tab_mid

    project, wing, ribs = foam
    fs = project.settings.foam
    assert fs.rib_tab_lower_shorter == 3.0
    n = 0
    for st, rib in pairs(wing, ribs):
        for r in tab_ranges(project, wing, st):
            mid = tab_mid(st, r)
            prof = Polygon(st.airfoil.loop() * st.chord).buffer(0)
            prof = affinity.scale(prof, 1.0, _scale(st), origin=(0, 0))
            # смуга урівень з поверхнею (вище/нижче тіла нервюри) — довжина виступу по хорді
            skin_zone = rib.outline.intersection(prof.exterior.buffer(0.3))
            top = skin_zone.intersection(box(r[0] - 5, mid, r[1] + 5, 100))
            bot = skin_zone.intersection(box(r[0] - 5, -100, r[1] + 5, mid))
            if top.is_empty:
                continue  # виступ не цієї частини (N/T)
            wt = top.bounds[2] - top.bounds[0]
            wb = bot.bounds[2] - bot.bounds[0]
            assert wt == pytest.approx(fs.rib_tab_length, abs=0.5), rib.id
            assert wb == pytest.approx(fs.rib_tab_length - fs.rib_tab_lower_shorter, abs=0.5)
            n += 1
    assert n > 0
