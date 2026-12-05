from pathlib import Path

import numpy as np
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

NO_KEY = "foam:\n  key_length: 0\n"


def build(d: Path, settings: str | None = None, bed: tuple[float, float] | None = None):
    p = make_foam_project(d)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["root_airfoil"] = "naca2412"
    if bed:
        data["laser"]["bed"] = {"x": bed[0], "y": bed[1]}
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    if settings:
        (d / "settings.yaml").write_text(settings, encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    parts = build_spar_web_parts(project, wing)
    return project, wing, [q for q in parts if "-WEB-" in q.id]  # без ключів (test_joint_keys)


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


def test_modules_one_per_panel_and_half(webs):
    """Стінка ріжеться по стиках обшивки: модуль на кожну панель кожної половини."""
    project, wing, parts = webs
    ids = sorted(p.id for p in parts)
    assert ids == sorted(f"W{n}-WEB-{s}" for n in (1, 2) for s in "RL")
    k = project.settings.foam.key_length
    for p in parts:
        pan = wing.panels[int(p.id[1]) - 1]
        y0, y1 = sorted(abs(v) for v in (p.outline.bounds[0], p.outline.bounds[2]))
        # біля кореня й зламу — кишеня під ключ, на законцівці — до кінця
        assert y0 >= pan.y0 + 0.8 * k
        assert y1 <= pan.y1 + 3
        if pan.index == 0:
            assert y1 <= pan.y1 - 0.8 * k
        assert (p.outline.bounds[0] > 0) == p.id.endswith("R")


def test_no_web_in_pockets(webs):
    """Біля кореня й зламу на key_length стінки немає; трохи далі — є."""
    from avia.parts2d.spar_web import web_point

    project, wing, parts = webs
    whole = unary_union([p.outline for p in parts])
    k = project.settings.foam.key_length
    for pan in wing.panels:
        ends = [0.0] + ([pan.length] if pan.index < len(wing.panels) - 1 else [])
        for s0 in ends:
            for dist, inside in ((k - 2, False), (5.0, False), (k + 3, True)):
                s = s0 + dist if s0 == 0 else s0 - dist
                pt = web_point(wing, pan.index, s / pan.length, 0.0)
                for sign in (1, -1):
                    assert whole.contains(Point(sign * pt[1], pt[2])) == inside, (pan.index, s)


def test_z_joints_inside_module(example_dir):
    """Модуль довший за поле лазера — Z-стики всередині модуля, далеко від стиків обшивки й
    нервюр; частини стикаються по Z-лінії."""
    project, wing, parts = build(example_dir, bed=(170, 170))
    offset = project.settings.foam.spar_joint_offset
    rib_ys = [s.y for s in wing.stations]
    w1 = sorted(
        (p for p in parts if p.id.startswith("W1-WEB-R")), key=lambda p: p.outline.bounds[0]
    )
    assert [p.id for p in w1] == ["W1-WEB-R1", "W1-WEB-R2"]
    seam = w1[0].outline.intersection(w1[1].outline)
    assert seam.length > 0
    yj = seam.centroid.x
    assert abs(yj) >= offset and abs(wing.panels[0].y1 - yj) >= offset
    assert all(abs(yj - r) > Z_STEP / 2 for r in rib_ys)
    w, h = usable_sheet(project.materials["xps-4.5"], project.spec.laser.bed)
    for p in parts:
        minx, miny, maxx, maxy = p.outline.bounds
        assert min(maxx - minx, maxy - miny) <= h and max(maxx - minx, maxy - miny) <= w


def test_interlock_slots_complement_ribs(webs):
    project, wing, parts = webs
    whole = unary_union([p.outline for p in parts])
    from avia.parts2d.spar_web import in_pocket

    for st, y, lo, mid, hi, ylo, yhi, _en in web_profile(project, wing):
        if y > wing.half_span - 5 or in_pocket(project, wing, st):
            continue  # законцівка — край стінки; у кишені стінки немає
        # уздовж нервюри (на вусі вона нахилена): вище середини — проріз, нижче — стінка є
        assert not whole.contains(Point(0.5 * (y + yhi), 0.5 * (mid + hi)))
        assert whole.contains(Point(0.5 * (ylo + y), 0.5 * (lo + mid)))


def test_break_slot_is_double_width(example_dir):
    """Без ключів (key_length = 0) стінка доходить до стику, прорізи — під подвійні нервюри."""
    project, wing, parts = build(example_dir, NO_KEY)
    whole = unary_union([p.outline for p in parts])
    t = project.materials["xps-4.5"].thickness.measured
    brk = next(row for row in web_profile(project, wing) if row[0].kind is StationKind.brk)
    _, y, lo, mid, hi, _, yhi, _ = brk
    z = 0.5 * (mid + hi)
    yc = 0.5 * (y + yhi)
    assert not whole.contains(Point(yc + 0.9 * t, z))  # подвійна нервюра: проріз ширший за t
    root = web_profile(project, wing)[0]
    # корінь теж подвійний: проріз −t…+t, далі — стінка
    assert whole.contains(Point(root[1] + t + 1.5, 0.5 * (root[2] + root[3])))


def test_impossible_split_reports(example_dir):
    with pytest.raises(ValueError, match="неможливо поділити"):
        build(example_dir, "foam:\n  spar_joint_offset: 400\n", bed=(170, 170))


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
    Стінка доходить до цієї грані, а її нижня половина заповнює проріз нервюри на всю
    товщину: від −t до 0 від площини станції."""
    import numpy as np

    project, wing, parts = webs
    st, y, lo, mid, hi, _, _, en = web_profile(project, wing)[-1]
    t = project.materials["xps-4.5"].thickness.measured
    en = np.array(en) / np.hypot(*en)
    n = np.array([en[1], -en[0]])
    n = n if n[0] > 0 else -n  # назовні від кореня
    for sign in (1.0, -1.0):  # обидві законцівки
        side = unary_union(
            [p.outline for p in parts if p.id.startswith(f"W2-WEB-{'R' if sign > 0 else 'L'}")]
        )
        pts = np.array(side.exterior.coords) * [sign, 1.0]
        rel = pts - [y, mid]
        assert (rel @ n).max() == pytest.approx(0.0, abs=0.05)  # кінець — на грані нервюри
        # нижня половина — суцільна на всю товщину нервюри
        for d in (-t + 0.3, -t / 2, -0.3):
            q = np.array([y, mid]) + n * d - en * 0.5 * (mid - lo)
            assert side.contains(Point(sign * q[0], q[1])), d
        # верхня половина — проріз під нервюру на всю її товщину
        for d in (-t + 0.3, -t / 2, -0.3):
            q = np.array([y, mid]) + n * d + en * 0.5 * (hi - mid)
            assert not side.contains(Point(sign * q[0], q[1])), d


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
    from avia.parts2d.spar_web import pocket_range

    rib_ys = sorted(s.y for s in wing.stations)
    joints = [abs(j) for j in _joints(parts)]
    webs_y = [pocket_range(project, wing, p.index) for p in wing.panels]
    room = project.settings.foam.spar_tab_length + 10
    for a, b in zip(rib_ys, rib_ys[1:], strict=False):
        inside = [y for y in ys if a < y < b]
        assert len(inside) <= 1
        # проліт з достатньою ділянкою стінки (поза кишенею)
        free = max(min(b, y1) - max(a, y0) for y0, y1 in webs_y)
        if free >= room and not any(a < j < b for j in joints):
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


def test_root_slot_fits_double_rib(example_dir):
    """Проріз стінки біля кореня — під дві нервюри (−t…+t), верхня половина."""
    import numpy as np

    project, wing, parts = build(example_dir, NO_KEY)
    whole = unary_union([p.outline for p in parts])
    st, y, lo, mid, hi, *_ = web_profile(project, wing)[0]
    t = project.materials["xps-4.5"].thickness.measured
    zq = 0.5 * (mid + hi)
    for yq in np.linspace(-t + 0.3, t - 0.3, 5):
        assert not whole.contains(Point(yq, zq))
    assert whole.contains(Point(t + 1.5, zq)) and whole.contains(Point(-t - 1.5, zq))


def test_end_ribs_have_no_web_slot(webs):
    """Торцеві нервюри (корінь, злам) — у кишені під ключ: замість прорізу «у замок» їх
    розрізає ключ; проміжні поза кишенею — з прорізом."""
    from avia.parts2d import build_rib_parts
    from avia.parts2d.foam_ribs import foam_rib_body, web_slot_bounds
    from avia.parts2d.spar_web import in_pocket

    project, wing, _ = webs
    ribs = {r.id: r for r in build_rib_parts(project, wing)}
    for st in wing.stations:
        body, u = foam_rib_body(project, wing, st)
        lo, mid, hi = web_slot_bounds(body, u)
        slot = Point(u, 0.5 * (lo + mid))  # нижня половина на лінії стінки (проріз нервюри)
        if st.kind in (StationKind.root, StationKind.brk):
            # у кишені: розрізана ключем — на лінії стінки матеріалу немає на всю висоту,
            # а прорізу «у замок» (до середини) немає
            n, tl = ribs[st.id + "N"], ribs[st.id + "T"]
            assert in_pocket(project, wing, st)
            assert not n.outline.contains(slot) and not tl.outline.contains(slot)
            assert n.outline.bounds[2] < u < tl.outline.bounds[0]
            continue
        if st.kind is StationKind.fill and not in_pocket(project, wing, st):
            assert not ribs[st.id].outline.contains(slot), st.id


@pytest.mark.parametrize("tip_chord", [115, 120])
def test_outline_survives_nesting_moves(example_dir, tip_chord):
    """Проріз кінцевої нервюри може збігтися з торцем стінки (glider2000 з центропланом без
    звуження, хорда 120 на зламі): перемичка нульової ширини після зсуву в розкладці давала
    самоперетин — «некоректний контур». Контур без таких перемичок."""
    from shapely import affinity

    p = make_foam_project(example_dir)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["panels"][0]["tip_chord"] = tip_chord
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    for q in build_spar_web_parts(project, wing):
        for ang in (0.0, 33.3, 90.0, 180.0):
            for d in (0.0, 1.0, 123.456, 1000.0):
                g = affinity.translate(affinity.rotate(q.outline, ang, origin=(0, 0)), d, d)
                assert g.is_valid, (q.id, ang, d)


def test_lower_web_tab_shorter_than_upper(webs):
    """Нижній виступ стінки коротший за верхній на spar_tab_lower_shorter (центр той самий):
    низ стінки не сплутати з верхом на збиранні."""
    from avia.parts2d.spar_web import surface_w, web_point, web_tabs

    project, wing, parts = webs
    fs = project.settings.foam
    assert fs.spar_tab_lower_shorter == 3.0
    whole = unary_union([p.outline for p in parts])
    for tab in web_tabs(project, wing):
        p = wing.panels[tab.panel]
        tc = 0.5 * (tab.t0 + tab.t1)
        lengths = []
        for side, inward in ((0, 0.3), (1, -0.3)):  # низ, верх: смуга біля самої поверхні
            ts = np.linspace(tc - 20 / p.length, tc + 20 / p.length, 801)
            inside = [
                t
                for t in ts
                if whole.contains(
                    Point(
                        *web_point(
                            wing, tab.panel, t, surface_w(wing, tab.panel, t)[side] + inward
                        )[1:]
                    )
                )
            ]
            lengths.append((max(inside) - min(inside)) * p.length)
        low, up = lengths
        assert up == pytest.approx(fs.spar_tab_length, abs=0.2)
        assert low == pytest.approx(fs.spar_tab_length - fs.spar_tab_lower_shorter, abs=0.2)


@pytest.mark.parametrize("bed", [None, (170.0, 170.0)])  # 170 — модулі діляться Z-стиками
def test_web_pieces_marked_in_and_out(example_dir, bed):
    """Кожен шматок стінки: «IN» біля кінця до кореня, «OUT» — до законцівки (як на ключі
    зламу), між ними ID."""
    from shapely.geometry import LineString

    from avia.parts2d.font import text_strokes

    project, wing, parts = build(example_dir, bed=bed)
    th = project.settings.parts.engrave_text_height
    n_in, n_out = len(text_strokes("IN", th)), len(text_strokes("OUT", th))
    assert any(p.id[-1].isdigit() for p in parts) == (bed is not None)
    for q in parts:
        assert not q.warnings, q.id
        assert all(q.outline.contains(LineString(s)) for s in q.engrave)
        n_id = len(text_strokes(q.id, th))
        mine = q.engrave[len(q.engrave) - n_id - n_out - n_in :]
        x_in = np.abs(np.vstack(mine[:n_in])[:, 0]).mean()
        x_out = np.abs(np.vstack(mine[n_in : n_in + n_out])[:, 0]).mean()
        x_id = np.abs(np.vstack(mine[n_in + n_out :])[:, 0]).mean()
        assert x_in < x_id < x_out, q.id
