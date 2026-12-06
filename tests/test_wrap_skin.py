from pathlib import Path

import numpy as np
import pytest
import yaml
from foam_support import make_foam_project
from shapely import affinity
from shapely.geometry import Polygon

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import build_wing
from avia.parts2d import build_sheeting_parts
from avia.parts2d.wrap_skin import N_SIDE, panel_stations, wrap_curve


def build(d: Path, airfoil: str = "naca2412", depth: float | None = 0.0):
    """``depth`` — foam.skin_neutral_depth; 0 — розгортка по зовнішній поверхні (геометричні
    перевірки нижче), None — значення за замовчуванням."""
    p = make_foam_project(d)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["root_airfoil"] = airfoil
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    if depth is not None:
        with (d / "settings.yaml").open("a", encoding="utf-8") as f:
            f.write(f"foam:\n  skin_neutral_depth: {depth}\n")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    return project, wing, {q.id: q for q in build_sheeting_parts(project, wing)}


@pytest.fixture
def skins(example_dir):
    return build(example_dir)


def length(pts: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def test_one_mirrored_pair_per_panel(skins):
    project, wing, parts = skins
    assert set(parts) == {"W1-SKIN-R", "W1-SKIN-L", "W2-SKIN-R", "W2-SKIN-L"}
    for q in parts.values():
        assert q.quantity == 1 and q.material == "xps-3" and not q.warnings
    r, left = parts["W2-SKIN-R"].outline, parts["W2-SKIN-L"].outline
    assert r.area == pytest.approx(left.area)
    mirrored = affinity.scale(r, -1, 1, origin=(0, 0))
    mirrored = affinity.translate(mirrored, -mirrored.bounds[0], 0)
    assert mirrored.symmetric_difference(left).area < 1e-6 * r.area
    assert r.symmetric_difference(left).area > 0.01 * r.area  # саме дзеркало, не копія


def test_developed_width_is_outer_contour_length(skins):
    project, wing, parts = skins
    root = panel_stations(wing, 0)[0]
    contour = length(wrap_curve(root))
    af = root.airfoil
    exact = length(np.column_stack([af.x, af.upper]) * root.chord) + length(
        np.column_stack([af.x, af.lower]) * root.chord
    )
    assert contour == pytest.approx(exact, rel=0.01)
    # площа розгортки = середній контур × довжина панелі (конус)
    tip = panel_stations(wing, 0)[-1]
    expected = 0.5 * (contour + length(wrap_curve(tip))) * wing.panels[0].length
    # площа за зовнішнім контуром (без пазів під виступи)
    shell = Polygon(parts["W1-SKIN-R"].outline.exterior)
    assert shell.area == pytest.approx(expected, rel=0.01)


def test_fold_and_two_bevel_lines(skins):
    """Згин по носку і дві лінії скосу — біля нижньої й верхньої ЗК, там, де профіль
    тонший за дві обшивки (обидві частини сточуються, ЗК гостра)."""
    from avia.parts2d.wrap_skin import bevel_lengths

    project, wing, parts = skins
    glue = project.settings.foam.te_glue_width
    skin = project.materials["xps-3"].thickness.measured
    q = parts["W1-SKIN-R"]
    fold, bev_a, bev_b = q.engrave[0], q.engrave[1], q.engrave[2]
    root = panel_stations(wing, 0)[0]
    curve = wrap_curve(root)
    lower_len = length(curve[:N_SIDE])
    total = length(curve)
    _, miny, _, maxy = q.outline.bounds
    assert maxy - miny == pytest.approx(total, rel=0.02)

    lo, up = bevel_lengths(project, root)
    # довжина скосу: до місця, де товщина профілю = 2 обшивки
    th = root.airfoil.thickness() * root.chord
    x_meet = root.airfoil.x[(th < 2 * skin) & (root.airfoil.x > 0.3)].min() * root.chord
    assert up == pytest.approx(root.chord - x_meet, abs=1.5)
    assert lo == pytest.approx(root.chord - x_meet, abs=1.5)
    assert min(lo, up) >= glue

    # обидві лінії — біля протилежних країв розгортки; згин — між ними
    ys = sorted([bev_a[0, 1], bev_b[0, 1]])
    assert ys[0] - miny == pytest.approx(min(lo, up), abs=1.5) or ys[0] - miny == pytest.approx(
        max(lo, up), abs=1.5
    )
    assert maxy - ys[1] == pytest.approx(lo, abs=1.5) or maxy - ys[1] == pytest.approx(up, abs=1.5)
    assert ys[0] < fold[0, 1] < ys[1]
    dist_low_edge = min(fold[0, 1] - miny, maxy - fold[0, 1])
    assert dist_low_edge == pytest.approx(min(lower_len, total - lower_len), rel=0.03)


def test_built_up_keeps_dbox(example_dir):
    project = load_project(example_dir / "project.yaml")
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    ids = {q.id for q in build_sheeting_parts(project, wing)}
    assert ids == {"W1-SKT", "W1-SKB", "W2-SKT", "W2-SKB"}


def test_tab_slots_where_rib_tabs_land(skins):
    """Наскрізні пази розгортки: по два (верх і низ) на кожну проміжну нервюру панелі;
    після згинання — на лінії нервюри над її виступами."""
    from shapely.geometry import LineString, Polygon

    from avia.parts2d.foam_ribs import tab_ranges
    from avia.parts2d.wrap_skin import wrap_curve_2d

    project, wing, parts = skins
    q = parts["W1-SKIN-R"]
    sts = panel_stations(wing, 0)
    tabbed = [st for st in sts[1:-1] if tab_ranges(project, wing, st)]
    holes = [Polygon(h) for h in q.outline.interiors]
    assert tabbed and len(holes) >= 2 * len(tabbed)  # ще й пази стінки (задача 11)

    fold = LineString(q.engrave[0])
    f0, f1 = np.asarray(fold.coords[0]), np.asarray(fold.coords[-1])
    d = (f1 - f0) / np.linalg.norm(f1 - f0)
    rib_t = project.materials["xps-4.5"].thickness.measured
    for st in tabbed:
        (r,) = tab_ranges(project, wing, st)
        uc = 0.5 * (r[0] + r[1])
        curve = wrap_curve_2d(st)
        le = N_SIDE - 1
        # дуга від носка до виступу по нижній і верхній поверхні
        arcs = []
        for side in (curve[le::-1], curve[le:]):
            k = int(np.argmin(np.abs(side[:, 0] - uc)))
            arcs.append(length(side[: k + 1]))
        t = (st.y - sts[0].y) / (sts[-1].y - sts[0].y)
        at_rib = [
            h
            for h in holes
            if abs(np.dot(np.asarray(h.centroid.coords[0]) - f0, d) - t * fold.length) < 1.5
        ]
        assert len(at_rib) == 2, st.id  # верх і низ
        dist = sorted(fold.distance(h.centroid) for h in at_rib)
        assert dist == pytest.approx(sorted(arcs), abs=1.5), st.id
        fs = project.settings.foam
        # нижній паз (ближчий до згину — низ коротший) — під коротший нижній виступ
        lo_h, up_h = sorted(at_rib, key=lambda h: fold.distance(h.centroid))
        for h, tab in (
            (up_h, fs.rib_tab_length),
            (lo_h, fs.rib_tab_length - fs.rib_tab_lower_shorter),
        ):
            # уздовж розмаху — товщина нервюри + посадка; площа — виступ × товщина
            c = np.asarray(h.centroid.coords[0])
            along = h.intersection(LineString([c, c + d * 20]))
            assert 2 * along.length == pytest.approx(rib_t, abs=0.3)
            assert h.area == pytest.approx(rib_t * tab, rel=0.1)


def test_web_slots_on_spar_line(skins):
    from shapely.geometry import Polygon

    from avia.parts2d.foam_ribs import tab_ranges
    from avia.parts2d.spar_web import web_tabs

    project, wing, parts = skins
    web_t = project.materials["xps-4.5"].thickness.measured
    fs = project.settings.foam
    for p in wing.panels:
        q = parts[f"W{p.index + 1}-SKIN-R"]
        n_rib = sum(
            len(tab_ranges(project, wing, st)) for st in panel_stations(wing, p.index)[1:-1]
        )
        n_web = sum(1 for t in web_tabs(project, wing) if t.panel == p.index)
        holes = [Polygon(h) for h in q.outline.interiors]
        assert n_web >= 1
        assert len(holes) == 2 * (n_rib + n_web)
        # пази стінки — витягнуті вздовж розмаху: площа ≈ виступ × товщина стінки
        web_like = [
            h for h in holes if h.area == pytest.approx(web_t * fs.spar_tab_length, rel=0.15)
        ]
        lower = fs.spar_tab_length - fs.spar_tab_lower_shorter
        web_low = [h for h in holes if h.area == pytest.approx(web_t * lower, rel=0.15)]
        assert len(web_like) >= n_web and len(web_low) >= n_web  # верхні й коротші нижні


def test_slots_on_station_planes_with_slanted_break_edge(example_dir):
    """Кінцевий край W1 — нервюра зламу в бісекторній площині: твірні розгортки від кореня до
    зламу різної довжини (верх коротший за низ). Пази — на площині своєї нервюри / виступу
    стінки, а не на тій самій частці твірної: верхній і нижній паз однієї нервюри — на тій
    самій відстані від кореневого краю вздовж розмаху."""
    from shapely.geometry import LineString, Polygon

    from avia.parts2d.foam_ribs import tab_ranges
    from avia.parts2d.spar_web import web_tabs

    project, wing, parts = build(example_dir, depth=None)
    q = parts["W1-SKIN-R"]
    sts = panel_stations(wing, 0)
    assert sts[-1].v_scale > 1.001  # злам — край обшивки скошений
    fold = LineString(q.engrave[0])
    f0, f1 = np.asarray(fold.coords[0]), np.asarray(fold.coords[-1])
    d = (f1 - f0) / np.linalg.norm(f1 - f0)
    holes = [Polygon(h) for h in q.outline.interiors]

    def along(h: Polygon) -> float:
        return float(np.dot(np.asarray(h.centroid.coords[0]) - f0, d))

    p = wing.panels[0]
    targets = [st.y - sts[0].y for st in sts[1:-1] if tab_ranges(project, wing, st)]
    targets += [(0.5 * (t.t0 + t.t1)) * p.length for t in web_tabs(project, wing) if t.panel == 0]
    for y in targets:
        at = [h for h in holes if abs(along(h) - y) < 3.0]
        assert len(at) == 2, y  # верх і низ
        # уздовж лінії згину: обидва — на відстані площини від кореня (кореневий край розгортки
        # трохи вигнутий через звуження — ±0.3 мм), і верх точно навпроти низу
        lo, up = (along(h) for h in at)
        assert lo == pytest.approx(y, abs=0.4) and up == pytest.approx(y, abs=0.4), y
        assert up == pytest.approx(lo, abs=0.1), y


# ------------------------------------------------- згин: довжина на глибині (skin-unfold)


def _two(tmp_path, depths):
    import shutil

    src = Path(__file__).parent.parent / "examples" / "glider"
    out = []
    for k in depths:
        dst = tmp_path / f"d{k}"
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("out"))
        out.append(build(dst, depth=k))
    return out


def test_bend_shortens_unfold_by_depth_times_turn(tmp_path):
    """Лист зберігає довжину на глибині d: розгортка поперек коротша за зовнішню довжину
    контуру на d × кут повороту (від ЗК низу до ЗК верху)."""
    from avia.parts2d.wrap_skin import wrap_curve_2d

    (_, wing, outer), (project, _, bent) = _two(tmp_path, (0.0, 1.0))
    t = project.materials["xps-3"].thickness.measured
    curve = wrap_curve_2d(panel_stations(wing, 0)[0])
    d = np.diff(curve, axis=0)
    turn = float(abs(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))[-1] - np.arctan2(d[0, 1], d[0, 0])))
    a, b = outer["W1-SKIN-R"].outline.bounds, bent["W1-SKIN-R"].outline.bounds
    shrink = (a[3] - a[1]) - (b[3] - b[1])
    # у носку радіус менший за глибину — там відрізки не коротшають до нуля, тож трохи менше
    assert 0.75 * t * turn < shrink < 1.05 * t * turn
    assert shrink > 8.0


def test_bend_moves_top_slots_toward_bottom(tmp_path):
    """Відстань між нижнім і верхнім пазом тієї самої нервюри коротшає на d × поворот
    контуру між ними (~180°): верхні пази стають на виступи."""
    gaps = []
    for _, _, parts in _two(tmp_path, (0.0, 1.0)):
        holes = [Polygon(h) for h in parts["W1-SKIN-R"].outline.interiors]
        # пази виступів нервюр витягнуті вздовж контуру (Y), стінки — уздовж розмаху (X)
        rib = [h for h in holes if h.bounds[3] - h.bounds[1] > h.bounds[2] - h.bounds[0]]
        x0 = min(h.centroid.x for h in rib)
        # верх і низ тієї самої нервюри — на одній твірній (зі звуженням вона похила)
        pair = sorted(h.centroid.y for h in rib if abs(h.centroid.x - x0) < 8.0)
        assert len(pair) == 2
        gaps.append(pair[1] - pair[0])
    assert gaps[0] - gaps[1] == pytest.approx(3.0 * np.pi, rel=0.2)


def test_lower_and_upper_depths_apply_from_the_fold(tmp_path):
    """Окремі глибини низу й верху: від лінії згину нижня половина (пази, ЗК) — як при
    глибині низу, верхня — як при глибині верху; лінія згину — на носку."""
    import shutil

    from shapely.geometry import LineString

    src = Path(__file__).parent.parent / "examples" / "glider"

    def measure(name, extra):
        d = tmp_path / name
        shutil.copytree(src, d)
        p = make_foam_project(d)
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        data["wing"]["root_airfoil"] = "naca2412"
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        with (d / "settings.yaml").open("a", encoding="utf-8") as f:
            f.write("foam:\n" + "".join(f"  {k}: {v}\n" for k, v in extra.items()))
        project = load_project(p)
        wing = build_wing(project, AirfoilLibrary.for_project(project))
        q = {x.id: x for x in build_sheeting_parts(project, wing)}["W1-SKIN-R"]
        fold = LineString(q.engrave[0])
        holes = [Polygon(h) for h in q.outline.interiors]
        f0, f1 = np.asarray(fold.coords[0]), np.asarray(fold.coords[-1])
        n = np.array([-(f1 - f0)[1], (f1 - f0)[0]]) / fold.length
        side = [float(np.dot(np.asarray(h.centroid.coords[0]) - f0, n)) for h in holes]
        ys = np.asarray(q.outline.exterior.coords) - f0
        ends = (float((ys @ n).min()), float((ys @ n).max()))
        return sorted(v for v in side if v < 0), sorted(v for v in side if v > 0), ends

    lo1, up1, e1 = measure("d1", {"skin_neutral_depth": 1.0})
    lo0, up0, e0 = measure("d0", {"skin_neutral_depth": 0.0})
    lo, up, e = measure("split", {"skin_neutral_depth_lower": 1.0, "skin_neutral_depth_upper": 0.0})
    # з якого боку від згину низ — визначаємо за даними: низ коротший
    if abs(e1[0]) > abs(e1[1]):
        lo1, up1, lo0, up0, lo, up = up1, lo1, up0, lo0, up, lo
        e1, e0, e = e1[::-1], e0[::-1], e[::-1]
    assert lo == pytest.approx(lo1, abs=0.05) and up == pytest.approx(up0, abs=0.05)
    assert abs(e[0]) == pytest.approx(abs(e1[0]), abs=0.05)
    assert abs(e[1]) == pytest.approx(abs(e0[1]), abs=0.05)
    assert abs(up0[0]) - abs(up1[0]) > 1.0  # глибина справді змінює верх


def test_default_depth_is_one(example_dir):
    project, _, _ = build(example_dir, depth=None)
    assert project.settings.foam.skin_neutral_depth == 1.0


def test_dxf_shows_inner_side_up(skins):
    """Розгортка лежить внутрішньою стороною догори (зовнішня — на столі, під скотчем):
    лазер гравіює згин і скоси зсередини. Перевірка за ознаками готової деталі, не за
    кодом віддзеркалення: корінь — ширший кінець (звуження), нижня ЗК — край, ближчий до
    згину (низ NACA 2412 коротший). Орієнтація (корінь→кінець, нижня ЗК→носок) у 2D має
    збігатися з видом на нижню поверхню зсередини крила; ліва — дзеркало."""
    from shapely.geometry import LineString

    project, wing, parts = skins
    le = N_SIDE - 1
    for pi in range(len(wing.panels)):
        sts = panel_stations(wing, pi)
        a3, b3 = wrap_curve(sts[0]), wrap_curve(sts[-1])
        assert length(a3[: le + 1]) < length(a3[le:])  # низ коротший — ознака нижньої ЗК
        s3 = b3[le] - a3[le]  # корінь → кінець по носку
        c3 = a3[le] - a3[0]  # нижня ЗК → носок
        n_in = a3[le + le // 2] - a3[le // 2]  # від нижньої поверхні всередину
        inside = np.sign(np.dot(np.cross(s3, c3), n_in))
        for side, expect in (("R", inside), ("L", -inside)):
            q = parts[f"W{pi + 1}-SKIN-{side}"]
            assert not q.mirrored_pair  # розкладка лише повертає, не віддзеркалює
            hull = q.outline.convex_hull
            f0, f1 = np.asarray(q.engrave[0][0]), np.asarray(q.engrave[0][-1])
            d = (f1 - f0) / np.linalg.norm(f1 - f0)
            nrm = np.array([-d[1], d[0]])

            def across(pt, hull=hull, nrm=nrm):
                return LineString([pt - nrm * 1e3, pt + nrm * 1e3]).intersection(hull)

            w0 = across(f0 + 0.2 * (f1 - f0)).length
            w1 = across(f0 + 0.8 * (f1 - f0)).length
            assert w0 != pytest.approx(w1, abs=1.0)
            s2 = d if w0 > w1 else -d
            mid = 0.5 * (f0 + f1)
            ends = np.asarray(across(mid).coords)
            lower_te = ends[int(np.argmin(np.linalg.norm(ends - mid, axis=1)))]
            c2 = mid - lower_te
            assert np.sign(s2[0] * c2[1] - s2[1] * c2[0]) == expect, q.id


def test_bottom_half_marked(skins):
    """«BOTTOM» гравіюється на нижній половині розгортки (між нижньою ЗК і згином), ID — на
    верхній: на збиранні зразу видно, куди спершу стінку й нервюри, а що загинати."""
    from shapely.geometry import LineString, MultiLineString

    from avia.parts2d.font import text_strokes
    from avia.parts2d.wrap_skin import BOTTOM_MARK

    project, wing, parts = skins
    n_mark = len(text_strokes(BOTTOM_MARK, 1.0))
    for q in parts.values():
        assert not q.warnings
        fold = LineString(q.engrave[0])
        lower_bevel = LineString(q.engrave[2])
        mark = MultiLineString([LineString(s) for s in q.engrave[3 : 3 + n_mark]])
        n_id = len(text_strokes(q.id, project.settings.parts.engrave_text_height))
        ident = MultiLineString([LineString(s) for s in q.engrave[-n_id:]])
        assert q.outline.contains(mark) and q.outline.contains(ident)
        assert mark.bounds[3] - mark.bounds[1] > 5.0  # видно на око
        # знак відстані від лінії згину: «BOTTOM» — з боку нижнього скосу, ID — з іншого
        f0, f1 = np.asarray(fold.coords[0]), np.asarray(fold.coords[-1])

        def side(g, f0=f0, f1=f1):
            c = np.asarray(g.centroid.coords[0]) - f0
            d = f1 - f0
            return np.sign(d[0] * c[1] - d[1] * c[0])

        assert side(mark) == side(lower_bevel) != side(ident), q.id


def test_skin_ends_marked_in_and_out(skins):
    """На нижній половині розгортки, як на стінці лонжерона: «IN» — біля краю до кореня
    панелі, «OUT» — біля краю до законцівки."""
    from shapely.geometry import LineString

    from avia.parts2d.font import text_strokes
    from avia.parts2d.wrap_skin import BOTTOM_MARK, BOTTOM_MARK_H

    project, wing, parts = skins
    n_b = len(text_strokes(BOTTOM_MARK, 1.0))
    n_in, n_out = len(text_strokes("IN", 1.0)), len(text_strokes("OUT", 1.0))
    for q in parts.values():
        assert not q.warnings
        fold = np.asarray(q.engrave[0])  # від кореня панелі до кінця
        d = (fold[-1] - fold[0]) / np.linalg.norm(fold[-1] - fold[0])
        ins = q.engrave[3 + n_b : 3 + n_b + n_in]
        outs = q.engrave[3 + n_b + n_in : 3 + n_b + n_in + n_out]
        assert all(q.outline.contains(LineString(s)) for s in (*ins, *outs))
        s_in = float(np.dot(np.vstack(ins).mean(axis=0) - fold[0], d))
        s_out = float(np.dot(np.vstack(outs).mean(axis=0) - fold[0], d))
        span = float(np.linalg.norm(fold[-1] - fold[0]))
        assert s_in < span / 3 and s_out > 2 * span / 3, q.id
        assert np.ptp(np.vstack(ins)[:, 1]) > 0.6 * BOTTOM_MARK_H  # великі, як «BOTTOM»
        # на нижній половині — з того самого боку від згину, що й нижній скос
        lo_b = np.asarray(q.engrave[2])

        def side(pt, f0=fold[0], d=d):
            c = pt - f0
            return np.sign(d[0] * c[1] - d[1] * c[0])

        assert side(np.vstack(ins).mean(axis=0)) == side(lo_b.mean(axis=0)), q.id
