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
    # кінці — на зовнішній грані кінцевих нервюр (трохи за розмахом)
    assert minx == pytest.approx(-wing.half_span, abs=3) and maxx == pytest.approx(
        wing.half_span, abs=3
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
    # корінь теж подвійний: проріз −t…+t, далі — стінка
    assert whole.contains(Point(root[1] + t + 1.5, 0.5 * (root[2] + root[3])))


def test_impossible_split_reports(example_dir):
    with pytest.raises(ValueError, match="неможливо поділити"):
        build(example_dir, "foam:\n  spar_joint_offset: 400\n")


# ---------------------------------------------------------- виступи стінки (задача 11)


def _joints(parts):
    """Y стиків стінки: межі між сусідніми частинами."""
    xs = sorted((p.outline.bounds[0], p.outline.bounds[2]) for p in parts)
    return [0.5 * (a[1] + b[0]) for a, b in zip(xs, xs[1:], strict=False)]


def test_web_tabs_spread_symmetric_and_clear_of_joints(webs):
    from avia.parts2d.spar_web import web_tabs

    project, wing, parts = webs
    fs = project.settings.foam
    tabs = web_tabs(project, wing)
    ys = [
        wing.panels[t.panel].y0
        + 0.5 * (t.t0 + t.t1) * (wing.panels[t.panel].y1 - wing.panels[t.panel].y0)
        for t in tabs
    ]
    assert len(ys) >= 3
    assert {t.panel for t in tabs} == {p.index for p in wing.panels}  # кожна панель
    assert ys[0] < 0.25 * wing.half_span and ys[-1] > 0.75 * wing.half_span  # увесь розмах
    assert all(b - a >= 0.5 * fs.spar_tab_pitch for a, b in zip(ys, ys[1:], strict=False))
    rib_ys = [s.y for s in wing.stations]
    for y in ys:
        assert min(abs(y - r) for r in rib_ys) >= fs.spar_tab_length / 2 + 2  # не на нервюрі
        for j in _joints(parts):  # не на стику (на жодній половині)
            assert abs(abs(j) - y) >= fs.spar_tab_length / 2 + Z_STEP / 2


def test_web_tabs_reach_outer_surface(webs):
    from avia.parts2d.spar_web import surface_w, web_point, web_tabs

    project, wing, parts = webs
    whole = unary_union([p.outline for p in parts])
    for tab in web_tabs(project, wing):
        tc = 0.5 * (tab.t0 + tab.t1)
        lo, hi = surface_w(wing, tab.panel, tc)
        for sign in (1.0, -1.0):  # обидві половини
            for w, inward in ((hi, -0.3), (lo, 0.3)):
                q = web_point(wing, tab.panel, tc, w + inward)
                assert whole.contains(Point(sign * q[1], q[2]))
                q = web_point(wing, tab.panel, tc, w - inward)
                assert not whole.contains(Point(sign * q[1], q[2]))
        # поруч із виступом стінка — лише до внутрішньої поверхні обшивки
        t_out = tab.t1 + 3 / wing.panels[tab.panel].length
        q = web_point(wing, tab.panel, t_out, surface_w(wing, tab.panel, t_out)[1] - 1.0)
        assert not whole.contains(Point(q[1], q[2]))


def test_spar_tab_length_zero_disables(example_dir):
    from avia.parts2d.spar_web import web_tabs

    project, wing, _ = build(example_dir, "foam:\n  spar_tab_length: 0\n")
    assert web_tabs(project, wing) == []


def test_web_end_fills_tip_rib_slot(webs):
    """Кінцева нервюра стоїть усередині обшивки (зовнішня грань — на площині станції).
    Стінка доходить до цієї грані, а її верхня половина заповнює проріз нервюри на всю
    товщину: від −t до 0 від площини станції."""
    import numpy as np

    project, wing, parts = webs
    whole = unary_union([p.outline for p in parts])
    st, y, lo, mid, hi, _, _, en = web_profile(project, wing)[-1]
    t = project.materials["xps-4.5"].thickness.measured
    en = np.array(en) / np.hypot(*en)
    n = np.array([en[1], -en[0]])
    n = n if n[0] > 0 else -n  # назовні від кореня
    for sign in (1.0, -1.0):  # обидві законцівки
        pts = np.array(whole.exterior.coords) * [sign, 1.0]
        rel = pts - [y, mid]
        assert (rel @ n).max() == pytest.approx(0.0, abs=0.05)  # кінець — на грані нервюри
        # верхня половина — суцільна на всю товщину нервюри
        for d in (-t + 0.3, -t / 2, -0.3):
            q = np.array([y, mid]) + n * d + en * 0.5 * (hi - mid)
            assert whole.contains(Point(sign * q[0], q[1])), d
        # нижня половина — проріз під нервюру на всю її товщину
        for d in (-t + 0.3, -t / 2, -0.3):
            q = np.array([y, mid]) + n * d - en * 0.5 * (mid - lo)
            assert not whole.contains(Point(sign * q[0], q[1])), d


def _tab_ys(wing, tabs):
    return sorted(
        wing.panels[t.panel].y0
        + 0.5 * (t.t0 + t.t1) * (wing.panels[t.panel].y1 - wing.panels[t.panel].y0)
        for t in tabs
    )


def test_web_tab_in_every_bay_without_joint(webs):
    """За замовчуванням (spar_tab_pitch = 0) — по виступу в кожному прольоті між нервюрами.
    У короткому прольоті зі стиком стінки (Z-ступінь посередині) виступ не вміщується."""
    from avia.parts2d.spar_web import web_tabs

    project, wing, parts = webs
    ys = _tab_ys(wing, web_tabs(project, wing))
    rib_ys = sorted(s.y for s in wing.stations)
    joints = [abs(j) for j in _joints(parts)]
    for a, b in zip(rib_ys, rib_ys[1:], strict=False):
        inside = [y for y in ys if a < y < b]
        assert len(inside) <= 1
        if not any(a < j < b for j in joints):
            assert len(inside) == 1, (a, b)


def test_web_tab_shifted_off_joint_in_long_bay(example_dir):
    """Довгі прольоти (крок нервюр 100 мм): виступ є й у прольоті зі стиком — поруч зі
    стиком, не на ньому."""
    from avia.parts2d.spar_web import web_tabs

    project, wing, parts = build(example_dir, "wing:\n  rib_pitch_max: 100\n")
    fs = project.settings.foam
    ys = _tab_ys(wing, web_tabs(project, wing))
    rib_ys = sorted(s.y for s in wing.stations)
    bays = list(zip(rib_ys, rib_ys[1:], strict=False))
    assert len(ys) == len(bays)
    joints = [abs(j) for j in _joints(parts)]
    with_joint = [(a, b) for a, b in bays if any(a < j < b for j in joints)]
    assert with_joint
    for a, b in with_joint:
        (y,) = [y for y in ys if a < y < b]
        assert all(abs(y - j) >= fs.spar_tab_length / 2 + Z_STEP / 2 for j in joints)


def test_root_slot_fits_double_rib(webs):
    """Проріз стінки біля кореня — під дві нервюри (−t…+t), нижня половина."""
    import numpy as np

    project, wing, parts = webs
    whole = unary_union([p.outline for p in parts])
    st, y, lo, mid, hi, *_ = web_profile(project, wing)[0]
    t = project.materials["xps-4.5"].thickness.measured
    zq = 0.5 * (lo + mid)
    for yq in np.linspace(-t + 0.3, t - 0.3, 5):
        assert not whole.contains(Point(yq, zq))
    assert whole.contains(Point(t + 1.5, zq)) and whole.contains(Point(-t - 1.5, zq))
