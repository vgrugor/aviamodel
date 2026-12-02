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


def build(d: Path, airfoil: str = "naca2412"):
    p = make_foam_project(d)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["root_airfoil"] = airfoil
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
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
        for h in at_rib:
            # уздовж розмаху — товщина нервюри + посадка; площа — виступ × товщина
            c = np.asarray(h.centroid.coords[0])
            along = h.intersection(LineString([c, c + d * 20]))
            assert 2 * along.length == pytest.approx(rib_t, abs=0.3)
            assert h.area == pytest.approx(rib_t * project.settings.foam.rib_tab_length, rel=0.1)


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
        assert len(web_like) >= 2 * n_web
