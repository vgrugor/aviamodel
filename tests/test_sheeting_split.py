import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import Polygon, box

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import build_fuselage, build_wing
from avia.nesting import grain_rotation, split_for_sheet, usable_sheet
from avia.parts2d import Part2D, build_fuselage_parts, build_sheeting_parts
from avia.parts2d.unfold import unfold_ruled

T = np.linspace(0, np.pi / 2, 50)


def strip_poly(u):
    return Polygon(np.vstack([u.a, u.b[::-1]]))


def test_cylinder_unfolds_to_rectangle():
    a = np.column_stack([np.zeros_like(T), 30 * np.cos(T), 30 * np.sin(T)])
    u = unfold_ruled(a, a + [200, 0, 0])
    p = strip_poly(u)
    minx, miny, maxx, maxy = p.bounds
    arc = np.sum(np.linalg.norm(np.diff(a, axis=0), axis=1))
    assert (maxx - minx, maxy - miny) == pytest.approx((200, arc))
    assert u.max_error < 1e-6


def test_cone_unfolds_isometrically():
    a = np.column_stack([np.zeros_like(T), 40 * np.cos(T), 40 * np.sin(T)])
    b = np.column_stack([np.full_like(T, 200), 20 * np.cos(T), 20 * np.sin(T)])
    u = unfold_ruled(a, b)
    assert u.max_error < 1e-6
    assert strip_poly(u).is_valid
    # краї зберігають довжину
    for c3, c2 in ((a, u.a), (b, u.b)):
        l3 = np.sum(np.linalg.norm(np.diff(c3, axis=0), axis=1))
        l2 = np.sum(np.linalg.norm(np.diff(c2, axis=0), axis=1))
        assert l2 == pytest.approx(l3)


def test_twisted_surface_detected():
    a = np.column_stack([np.zeros_like(T), 30 * np.cos(T), 30 * np.sin(T)])
    b = np.column_stack([np.full_like(T, 200), 30 * np.cos(T + 0.3), 45 * np.sin(T + 0.3)])
    assert unfold_ruled(a, b).max_error > 0.1


def load(example_dir: Path, edit=None):
    p = example_dir / "project.yaml"
    if edit:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        edit(data)
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return load_project(p)


def test_dbox_sheets(example_dir):
    project = load(example_dir)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    parts = {p.id: p for p in build_sheeting_parts(project, wing)}
    assert set(parts) == {"W1-SKT", "W1-SKB", "W2-SKT", "W2-SKB"}
    for pid, part in parts.items():
        assert part.quantity == 2 and part.grain_deg == 0.0
        panel = wing.panels[int(pid[1]) - 1]
        minx, _, maxx, _ = part.outline.bounds
        assert maxx - minx == pytest.approx(panel.length, rel=0.02)
        assert not part.warnings


def test_dbox_area_matches_surface(example_dir):
    """Площа розгортки = площа поверхні D-box (≈ середня дуга × довжина панелі)."""
    project = load(example_dir)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    top = next(p for p in build_sheeting_parts(project, wing) if p.id == "W1-SKT")
    le = project.materials["balsa-sq-6"].section.width
    cap_w = project.materials["carbon-3x1"].section.width

    def arc(st):
        c = st.chord
        u = np.linspace(le, wing.spar_position * c + cap_w / 2, 2000)
        v = np.interp(u / c, st.airfoil.x, st.airfoil.upper) * c * st.v_scale
        return np.sum(np.hypot(np.diff(u), np.diff(v)))

    ends = [s for s in wing.stations if s.y <= wing.panels[0].y1 + 1e-9]
    expected = 0.5 * (arc(ends[0]) + arc(ends[-1])) * wing.panels[0].length
    assert top.outline.area == pytest.approx(expected, rel=0.01)


def test_non_developable_sheet_warns(example_dir, monkeypatch):
    # реальна D-box ледь не розгортна навіть із закруткою: смуга вузька. Перевіряємо механізм
    # попередження з дуже малим допуском.
    import avia.parts2d.sheeting as sh

    monkeypatch.setattr(sh, "TOLERANCE", 0.02)
    project = load(
        example_dir,
        lambda d: d["wing"]["panels"][1].update(twist_deg=-8, tip_airfoil="naca2412"),
    )
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    parts = {p.id: p for p in sh.build_sheeting_parts(project, wing)}
    assert any("не розгортається" in w for w in parts["W2-SKT"].warnings)
    assert not parts["W1-SKT"].warnings  # центроплан без закрутки — конус


# ------------------------------------------------------------ розрізання


@pytest.fixture
def proj(example_dir):
    return load(example_dir)


def fits(project, part, material):
    w, h = usable_sheet(material, project.spec.laser.bed)
    rp = part.transformed(rotate_deg=grain_rotation(part, material))
    minx, miny, maxx, maxy = rp.cut_outline(material.laser.kerf).bounds
    m = project.settings.nesting.sheet_margin
    return maxx - minx + 2 * m <= w + 1e-6 and maxy - miny + 2 * m <= h + 1e-6


def test_small_part_not_split(proj):
    part = Part2D("P", "balsa-3", box(0, 0, 100, 40))
    assert split_for_sheet(part, proj.materials["balsa-3"], proj.spec.laser.bed, 3, 3) == [part]


def test_long_balsa_butt_joint(proj):
    m = proj.materials["balsa-3"]
    part = Part2D("P", "balsa-3", box(0, 0, 1100, 40), quantity=2)
    pieces = split_for_sheet(part, m, proj.spec.laser.bed, 3, 3)
    assert len(pieces) == 2
    assert sum(p.outline.area for p in pieces) == pytest.approx(1100 * 40)
    assert all(fits(proj, p, m) for p in pieces)
    assert [p.id for p in pieces] == ["P.1", "P.2"] and all(p.quantity == 2 for p in pieces)
    assert all(p.engrave for p in pieces)  # мітки стику на обох частинах


def test_plywood_puzzle_joint(proj):
    m = proj.materials["ply-3"]
    part = Part2D("P", "ply-3", box(0, 0, 900, 60), grain_deg=None)
    a, b = split_for_sheet(part, m, proj.spec.laser.bed, 3, 3)
    assert a.outline.intersection(b.outline).area == pytest.approx(0, abs=1e-6)
    assert a.outline.area + b.outline.area == pytest.approx(900 * 60, abs=1e-6)  # посадка 0 у ply-3
    assert len(b.outline.exterior.coords) > 10  # гнізда «пазла»
    assert all(fits(proj, p, m) for p in (a, b))


def test_cross_grain_bottom_split_into_strips(proj):
    lib = AirfoilLibrary.for_project(proj)
    fg = build_fuselage(proj, lib.get("ag35"))
    bottom = next(p for p in build_fuselage_parts(proj, fg) if p.id == "F-BOTTOM")
    m = proj.materials["balsa-3"]
    pieces = split_for_sheet(bottom, m, proj.spec.laser.bed, 3, 3)
    assert len(pieces) >= math.ceil(bottom.outline.bounds[2] - bottom.outline.bounds[0]) // 100
    assert sum(p.outline.area for p in pieces) == pytest.approx(bottom.outline.area, rel=1e-6)
    assert all(fits(proj, p, m) for p in pieces)
    assert all(p.grain_deg == 90.0 for p in pieces)


def test_cut_goes_into_preferred_zone(proj):
    m = proj.materials["balsa-3"]
    part = Part2D("P", "balsa-3", box(0, 0, 1100, 40), cut_zones=((520.0, 530.0),))
    a, b = split_for_sheet(part, m, proj.spec.laser.bed, 3, 3)
    assert a.outline.bounds[2] == pytest.approx(530)  # точка зони, найближча до середини
    assert all(fits(proj, p, m) for p in (a, b))
    # зона, у якій частини не вмістяться в лист, ігнорується — рівний поділ
    part = Part2D("P", "balsa-3", box(0, 0, 1100, 40), cut_zones=((100.0, 120.0),))
    a, _ = split_for_sheet(part, m, proj.spec.laser.bed, 3, 3)
    assert a.outline.bounds[2] == pytest.approx(550)


def test_fuselage_side_joint_under_doubler_and_bottom_staggered(tmp_path):
    # foam800 на полі лазера 400×400: борт 555 мм ріжеться на дві частини
    src = Path(__file__).parents[1] / "examples" / "foam800"
    shutil.copytree(src, tmp_path / "m", ignore=shutil.ignore_patterns("out"))
    p = tmp_path / "m" / "project.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["laser"]["bed"] = {"x": 400, "y": 400}
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    proj = load_project(p)
    af = AirfoilLibrary.for_project(proj).get(proj.spec.wing.root_airfoil)
    fg = build_fuselage(proj, af)
    parts = {q.id: q for q in build_fuselage_parts(proj, fg)}
    fs = proj.settings.fuselage

    def cut_of(pid):
        q = parts[pid]
        pieces = split_for_sheet(q, proj.materials[q.material], proj.spec.laser.bed, 3, 3)
        assert len(pieces) == 2
        return pieces[0].outline.bounds[2]

    side, bottom = cut_of("F-SIDE"), cut_of("F-BOTTOM")
    lap = fs.joint_doubler_overlap
    assert fg.s(fg.x_nose) + lap - 1e-6 <= side <= fg.s(fg.doubler_x_end) - lap + 1e-6
    assert abs(bottom - side) >= fs.joint_stagger
    assert any(abs(fg.s_bottom(fr.x) - bottom) < 1e-6 for fr in fg.formers)  # під шпангоутом
