from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import LineString, Point, box

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.geometry import StationKind, build_wing
from avia.parts2d import Part2D, build_rib_parts, thin_web_warnings
from avia.parts2d.wing_ribs import _board_panel, _cap_centers, _Ctx


def build(example_dir: Path, edit=None, settings=None):
    p = example_dir / "project.yaml"
    if edit:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        edit(data)
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    if settings:
        (example_dir / "settings.yaml").write_text(settings, encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    return project, wing, {r.id: r for r in build_rib_parts(project, wing)}


@pytest.fixture
def built(example_dir):
    return build(example_dir)


def station(wing, rid):
    return next(s for s in wing.stations if s.id == rid[:5])


def test_part_set_and_quantities(built):
    project, wing, ribs = built
    assert {"W-R00A", "W-R00B", "W-R09A", "W-R09B"} <= set(ribs)  # розрізані накладками V
    assert ribs["W-R00A"].quantity == 1 and ribs["W-R05"].quantity == 2
    assert ribs["W-R00A"].material == "ply-1.5" and ribs["W-R05"].material == "balsa-2"
    assert ribs["W-R00A"].grain_deg is None and ribs["W-R05"].grain_deg == 0.0
    assert sum(r.quantity for r in ribs.values()) == 34


def test_slot_width_is_cap_plus_clearance(built):
    project, wing, ribs = built
    cap = project.materials[project.spec.wing.materials.spar_cap].section
    clearance = project.materials["balsa-2"].laser.fit_clearance
    rib = ribs["W-R05"]
    st = station(wing, "W-R05")
    (u, w), _ = _cap_centers(_ctx(project, wing), st)[0]
    # горизонтальний переріз через паз верхньої полиці
    cut = LineString([(u - 20, w), (u + 20, w)]).difference(rib.outline)
    gaps = [
        g.length
        for g in getattr(cut, "geoms", [cut])
        if g.bounds[0] > u - 10 and g.bounds[2] < u + 10
    ]
    assert gaps == [pytest.approx(cap.width + clearance, abs=1e-6)]


def test_slot_bottom_matches_cap_axis(built):
    project, wing, ribs = built
    cap_h = project.materials[project.spec.wing.materials.spar_cap].section.height
    rib = ribs["W-R05"]
    st = station(wing, "W-R05")
    ((u, w_top), _), ((_, w_bot), _) = _cap_centers(_ctx(project, wing), st)
    # дно верхнього паза на w_top - h/2, дно нижнього — на w_bot + h/2
    assert rib.outline.contains(Point(u, w_top - cap_h / 2 - 0.2))
    assert not rib.outline.contains(Point(u, w_top - cap_h / 2 + 0.2))
    assert rib.outline.contains(Point(u, w_bot + cap_h / 2 + 0.2))
    assert not rib.outline.contains(Point(u, w_bot + cap_h / 2 - 0.2))


def test_sheeting_inset_only_in_dbox(built):
    project, wing, ribs = built
    st = station(wing, "W-R05")
    rib = ribs["W-R05"]
    c = st.chord
    af = st.airfoil
    t = project.materials["balsa-1.5"].thickness.measured
    for frac, inset in ((0.15, True), (0.6, False)):
        u = frac * c
        top_surface = float(np.interp(frac, af.x, af.upper)) * c
        col = rib.outline.intersection(LineString([(u, -50), (u, 50)]))
        top = col.bounds[3]
        expected = top_surface - t if inset else top_surface
        assert top == pytest.approx(expected, abs=0.1)


def test_le_and_te_cut_for_strips(built):
    project, wing, ribs = built
    le = project.materials["balsa-sq-6"].section.width
    te = project.materials["balsa-te-20x5"].section.width
    st = station(wing, "W-R05")
    minx, _, maxx, _ = ribs["W-R05"].outline.bounds
    assert minx == pytest.approx(le, abs=0.05)
    assert maxx == pytest.approx(st.chord - te, abs=0.05)


def test_jig_tabs_reach_common_board(built):
    project, wing, ribs = built
    ctx = _ctx(project, wing)
    for pidx, panel in enumerate(wing.panels):
        ends = []
        for rib in ribs.values():
            st = station(wing, rib.id)
            if _board_panel(st) != pidx:
                continue
            pts = np.asarray(rib.outline.exterior.coords)
            o = panel.le_point(0.0)
            p3 = st.origin + pts[:, :1] * np.array([1.0, 0, 0]) + pts[:, 1:2] * st.e_n
            ends.append(((p3 - o) @ panel.e_n).min())
        assert np.ptp(ends) < 1e-6, f"панель {pidx}: ніжки не на одній площині"
        assert min(ends) == pytest.approx(ctx.board[pidx]) if ctx.board else True


def test_tab_neck_narrower_than_leg(built):
    project, _, ribs = built
    s = project.settings.parts
    rib = ribs["W-R05"]
    miny = rib.outline.bounds[1]

    def widths(w):
        cut = rib.outline.intersection(LineString([(-1e3, w), (1e3, w)]))
        return sorted(g.length for g in getattr(cut, "geoms", [cut]))

    assert widths(miny + 0.3) == pytest.approx([s.jig_tab_width] * 2)
    cut = rib.outline.intersection(LineString([(-1e3, miny + 0.3), (1e3, miny + 0.3)]))
    for leg in cut.geoms:
        u0, _, u1, _ = leg.bounds
        strip = rib.outline.intersection(box(u0 - 0.01, -1e3, u1 + 0.01, 1e3))
        levels = np.linspace(miny + 0.3, miny + 10, 300)
        ws = []
        for w in levels:
            c = strip.intersection(LineString([(-1e3, w), (1e3, w)]))
            ws.append(c.length)
        # ширина падає з ширини ніжки до перешийка, потім виходить на тіло нервюри
        assert min(ws) == pytest.approx(s.jig_tab_width * s.jig_tab_neck, abs=1e-6)
    assert s.jig_tab_width * s.jig_tab_neck >= s.min_web


def test_labels_inside_parts(built):
    _, _, ribs = built
    for rib in ribs.values():
        assert rib.engrave, rib.id
        for stroke in rib.engrave:
            assert rib.outline.contains(LineString(stroke))


def test_example_ribs_have_no_thin_webs(built):
    _, _, ribs = built
    assert not any("перемичка" in w for r in ribs.values() for w in r.warnings)


def test_thin_tip_webs_reported(example_dir):
    # соснові полиці 5×3 біля законцівки лишають між пазами 0.4–2 мм
    _, _, ribs = build(example_dir, lambda d: d["wing"]["materials"].update(spar_cap="pine-5x3"))
    flagged = {r.id for r in ribs.values() if any("перемичка" in w for w in r.warnings)}
    assert flagged == {"W-R13", "W-R14", "W-R15"}


def test_thin_web_detector():
    ok = Part2D("ok", "m", box(0, 0, 40, 10))
    assert thin_web_warnings(ok, 3.0) == []
    neck = Part2D("neck", "m", box(0, 0, 40, 10).difference(box(18, 1, 22, 20)))  # перемичка 1 мм
    assert thin_web_warnings(neck, 3.0)


def test_lightening_holes_respect_min_web(example_dir):
    project, wing, ribs = build(example_dir, settings="parts:\n  lightening_holes: true\n")
    mw = project.settings.parts.min_web
    rib = ribs["W-R05"]
    assert len(rib.outline.interiors) >= 1
    assert not any("перемичка" in w for w in rib.warnings)
    from shapely.geometry import Polygon

    solid_without_holes = Polygon(rib.outline.exterior)
    for ring in rib.outline.interiors:
        assert Polygon(ring).distance(solid_without_holes.exterior) >= mw - 1e-6


def test_no_brace_no_split(example_dir):
    _, wing, ribs = build(example_dir, lambda d: d["wing"]["panels"][0].update(dihedral_deg=0))
    assert "W-R00" in ribs and "W-R00A" not in ribs
    assert "W-R09A" in ribs  # злам лишився


def test_design_writes_rib_dxfs(example_dir):
    assert main(["design", str(example_dir / "project.yaml")]) == 0
    files = sorted(p.stem for p in (example_dir / "out" / "ribs").glob("*.dxf"))
    assert "W-R05" in files and "W-R00A" in files and len(files) == 18


def _ctx(project, wing):
    from avia.parts2d import wing_ribs as wr

    mats = project.materials
    wm = project.spec.wing.materials
    ctx = _Ctx(
        project,
        wing,
        mats[wm.sheeting].thickness.measured,
        mats[wm.spar_cap],
        mats[wm.leading_edge].section.width,
        mats[wm.trailing_edge].section.width,
        mats[wm.dihedral_brace].thickness.measured,
        {},
    )
    bodies = {st.id: wr._body(ctx, st) for st in wing.stations}
    return _Ctx(**{**ctx.__dict__, "board": wr._boards(ctx, bodies)})


def test_root_station_is_root_kind(built):
    _, wing, _ = built
    assert wing.stations[0].kind is StationKind.root
