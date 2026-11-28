from dataclasses import replace

import pytest
from foam_support import make_foam_project, set_airfoil, use_purchased_horns
from shapely import affinity

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.config.models import WingConstruction
from avia.geometry import StationKind
from avia.model3d import assign_steps, build_bodies, find_collisions, step_titles
from avia.sizing import assemble


@pytest.fixture
def foam(example_dir):
    p = make_foam_project(example_dir)
    set_airfoil(example_dir, "naca2412")
    use_purchased_horns(example_dir)
    project = load_project(p)
    asm = assemble(project, AirfoilLibrary.for_project(project), 3.0, 1.0)
    return project, asm, build_bodies(asm)


def test_bodies_closed_and_present(foam):
    _, asm, bodies = foam
    ids = {b.id for b in bodies}
    assert {"W1-SKIN-R", "W1-SKIN-L", "W2-SKIN-R", "W2-SKIN-L"} <= ids
    assert any(i.startswith("W-WEB") for i in ids)
    for b in bodies:
        assert b.mesh.is_watertight and b.mesh.volume > 0, b.id


def test_double_break_rib_two_bodies_in_panel_planes(foam):
    project, asm, bodies = foam
    brk = next(s for s in asm.wing.stations if s.kind is StationKind.brk)
    rib = next(r for r in asm.ribs if r.id == brk.id)
    t = project.materials[rib.material].thickness.measured
    mine = [b for b in bodies if b.part == brk.id]
    assert sorted(b.id for b in mine) == sorted(
        f"{brk.id}{s}-{side}" for s in "ab" for side in "RL"
    )
    a = next(b for b in mine if b.id == brk.id + "a-R")
    b = next(b for b in mine if b.id == brk.id + "b-R")
    # кожна — профіль у площині панелі на товщину ≈ t, обрізаний по площині зламу
    full = rib.outline.area / brk.v_scale * t
    assert 0.8 * full < a.mesh.volume < 1.25 * full
    assert (
        a.mesh.intersection(b.mesh, engine="manifold").volume < 1e-3
    )  # стикаються, не перетинаються


def test_skin_volume_matches_part(foam):
    project, asm, bodies = foam
    t = project.materials["xps-3"].thickness.measured
    part = next(q for q in asm.sheeting if q.id == "W1-SKIN-R")
    body = next(b for b in bodies if b.id == "W1-SKIN-R")
    # плаский лист, зігнутий по носку, у згині мнеться (внутрішня поверхня коротша),
    # а біля ЗК обшивки сходяться — об'єм тіла трохи менший за площу × товщину
    ratio = body.mesh.volume / (part.outline.area * t)
    assert 0.8 < ratio <= 1.0


def test_foam_model_has_no_collisions(foam):
    _, _, bodies = foam
    failed: list = []
    assert find_collisions(bodies, failed=failed) == []
    assert failed == []  # усі пари справді перевірено


def test_shifted_web_collides(foam):
    _, asm, _ = foam
    moved = [
        replace(q, outline=affinity.translate(q.outline, 0, 2.0)) if q.id.startswith("W-WEB") else q
        for q in asm.sheeting
    ]
    cols = find_collisions(build_bodies(replace(asm, sheeting=moved)))
    hit = {c.a for c in cols} | {c.b for c in cols}
    assert any(h.startswith("W-WEB") for h in hit)


def test_foam_assembly_steps(foam):
    _, _, bodies = foam
    steps = assign_steps(bodies, construction=WingConstruction.foam_wrap)
    assert steps["W-R03-R"] == 1 and steps["W-WEB1"] == 1
    assert steps["W1-SKIN-R"] == 2
    assert steps["F-05"] > steps["W1-SKIN-R"]
    titles = step_titles(construction=WingConstruction.foam_wrap)
    assert "у замок" in titles[1] and "Обгортальна" in titles[2]


def test_web_tabs_pass_through_skin_slots(foam, monkeypatch):
    """Без пазів в обшивці виступи стінки в неї впираються — тобто пази справді на місці."""
    from avia.model3d import bodies as B

    _, asm, _ = foam
    monkeypatch.setattr(B, "_web_slot_boxes", lambda asm, panel: [])
    cols = find_collisions(build_bodies(asm))
    assert any({c.a[:5], c.b[:5]} & {"W-WEB"} and ("SKIN" in c.a or "SKIN" in c.b) for c in cols)


def test_tip_rib_inside_skin(foam):
    """Кінцева нервюра не виступає з обшивки: її зовнішня грань — на краю обшивки."""

    _, asm, bodies = foam
    b = {x.id: x for x in bodies}
    tip = next(s for s in asm.wing.stations if s.kind.value == "tip")
    pan = asm.wing.panels[-1]
    rib = b[f"{tip.id}-R"].mesh.vertices
    skin = b[f"W{pan.index + 1}-SKIN-R"].mesh.vertices
    # уздовж розмаху панелі; допуск 0.3 мм покриває нахил через кут установки крила
    e = pan.e_s
    assert (rib @ e).max() <= (skin @ e).max() + 0.3


def test_double_root_rib_one_per_half(foam):
    """Подвійна коренева нервюра: права — від площини кореня назовні, ліва — дзеркало;
    кожна половина обшивки лягає на свою нервюру на всю її товщину."""
    _, asm, bodies = foam
    b = {x.id: x for x in bodies}
    t = asm.project.materials["xps-4.5"].thickness.measured
    r, left = b["W-R00-R"].mesh.bounds, b["W-R00-L"].mesh.bounds
    assert r[0][1] == pytest.approx(0.0, abs=0.05) and r[1][1] == pytest.approx(t, abs=0.05)
    assert left[1][1] == pytest.approx(0.0, abs=0.05) and left[0][1] == pytest.approx(-t, abs=0.05)


def test_break_web_slot_matches_double_rib_footprint(foam):
    """Проріз стінки на зламі — рівно під слід двох нервюр зламу в площині стінки (нижче
    хорди ширший, вище — вужчий): ні зайвого зазору, ні перекриття."""
    import numpy as np
    from shapely.geometry import LineString, Polygon
    from shapely.ops import unary_union

    from avia.geometry import StationKind
    from avia.model3d.bodies import _wing_to_model

    _, asm, bodies = foam
    b = {x.id: x for x in bodies}
    inv = np.linalg.inv(_wing_to_model(asm))
    st = next(s for s in asm.wing.stations if s.kind is StationKind.brk)
    x_sp = st.origin[0] + asm.wing.spar_position * st.chord
    cl = asm.project.materials["xps-4.5"].laser.fit_clearance

    def footprint(ids):
        polys = []
        for k in ids:
            m = b[k].mesh.copy()
            m.apply_transform(inv)
            sec = m.section(plane_origin=[x_sp, 0, 0], plane_normal=[1, 0, 0])
            polys += [Polygon(e[:, 1:3]).buffer(0) for e in sec.discrete if len(e) >= 3]
        return unary_union(polys)

    ribs = footprint([st.id + "a-R", st.id + "b-R"])
    webs = footprint([k for k in b if k.startswith("W-WEB")])
    o = st.origin[1:3]
    en = st.e_n[1:3] / np.linalg.norm(st.e_n[1:3])
    along = np.array([en[1], -en[0]])
    checked = 0
    for w in np.linspace(-3, 3, 13):
        p = o + en * w
        line = LineString([p - along * 15, p + along * 15])
        rib_w = line.intersection(ribs).length
        if rib_w < 5:
            continue  # нижче/вище нервюр (там і стінки немає або проріз нервюри)
        centre = line.interpolate(0.5, normalized=True)
        gap = line.difference(webs)
        parts = [g for g in getattr(gap, "geoms", [gap]) if g.distance(centre) < 1e-6]
        if not parts or parts[0].length > 20:
            continue  # вище/нижче стінки
        assert parts[0].length == pytest.approx(rib_w + cl, abs=0.1), w
        checked += 1
    assert checked >= 3
