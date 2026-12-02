"""Фіксатор крила W-LOC (wing-locator/01)."""

from dataclasses import replace

import pytest
from foam_support import make_foam_project, set_airfoil, use_purchased_horns
from shapely import affinity

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import FormerKind
from avia.model3d import build_bodies, find_collisions
from avia.nesting.groups import assign_groups
from avia.parts2d.fuselage import locator_span
from avia.sizing import assemble


def build(d, settings: str = ""):
    p = make_foam_project(d)
    set_airfoil(d, "naca2412")
    use_purchased_horns(d)
    if settings:
        with (d / "settings.yaml").open("a", encoding="utf-8") as f:
            f.write(settings)
    project = load_project(p)
    return project, assemble(project, AirfoilLibrary.for_project(project), 3.0, 1.0)


@pytest.fixture
def foam(example_dir):
    return build(example_dir)


def _loc(asm):
    return next(q for q in asm.fuselage_parts if q.id == "W-LOC")


def test_locator_between_formers_and_sides(foam):
    project, asm = foam
    fg = asm.fuselage
    cl = project.settings.fuselage.wing_locator_clearance
    part = _loc(asm)
    assert part.quantity == 1 and part.material == project.spec.fuselage.materials.former
    bodies = {b.id: b for b in build_bodies(asm)}
    le = next(f for f in fg.formers if f.kind is FormerKind.wing_le)
    te = next(f for f in fg.formers if f.kind is FormerKind.wing_te)
    loc = bodies["W-LOC"].mesh.bounds
    assert loc[0][0] - bodies[le.id].mesh.bounds[1][0] == pytest.approx(cl, abs=0.05)
    assert bodies[te.id].mesh.bounds[0][0] - loc[1][0] == pytest.approx(cl, abs=0.05)
    # ширина — внутрішній просвіт між бортами з дублерами мінус зазор з кожного боку
    x0, x1, w = locator_span(project, fg)
    assert loc[1][1] - loc[0][1] == pytest.approx(w, abs=0.05)
    assert w == pytest.approx(min(le.inner_width, te.inner_width) - 2 * cl, abs=0.5)
    # верх пластини — на ложементі (нижня поверхня крила)
    assert loc[1][2] == pytest.approx(float(fg.top_edge(x0 + 0.5 * (x1 - x0))), abs=6)


def test_locator_group_and_mass(foam):
    project, asm = foam
    groups = assign_groups(asm)
    assert any(q.id == "W-LOC" for q in groups["W1-R"])
    assert not any(q.id == "W-LOC" for q in groups["F"])


def test_no_collisions_and_shift_hits_former(foam):
    _, asm = foam
    failed: list = []
    assert find_collisions(build_bodies(asm), failed=failed) == []
    assert failed == []
    moved = [
        replace(q, outline=affinity.translate(q.outline, 1.0, 0)) if q.id == "W-LOC" else q
        for q in asm.fuselage_parts
    ]
    cols = find_collisions(build_bodies(replace(asm, fuselage_parts=moved)))
    assert any("W-LOC" in (c.a, c.b) and "F-" in c.a + c.b for c in cols)


def test_locator_can_be_disabled(example_dir):
    _, asm = build(example_dir, "fuselage:\n  wing_locator: false\n")
    assert not any(q.id == "W-LOC" for q in asm.fuselage_parts)


def test_no_te_former_no_locator(foam):
    project, asm = foam
    fg = asm.fuselage
    no_te = replace(fg, formers=tuple(f for f in fg.formers if f.kind is not FormerKind.wing_te))
    assert locator_span(project, no_te) is None
