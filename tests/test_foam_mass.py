import pytest
from foam_support import make_foam_project, set_airfoil, use_purchased_horns

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.sizing import assemble


@pytest.fixture
def asm(example_dir):
    p = make_foam_project(example_dir)
    set_airfoil(example_dir, "naca2412")
    use_purchased_horns(example_dir)
    project = load_project(p)
    return project, assemble(project, AirfoilLibrary.for_project(project), 3.0, 1.0)


def items_by_id(asm_):
    return {i.id: i for i in asm_.mass_items()}


def test_foam_wing_items_are_parts_not_estimates(asm):
    project, a = asm
    items = items_by_id(a)
    wing = [i for i in items.values() if i.group == "wing"]
    assert not any(i.estimate for i in wing)
    assert {"W1-SKIN-R", "W1-SKIN-L", "W2-SKIN-R", "W2-SKIN-L"} <= set(items)
    assert any(k.startswith("W-WEB") for k in items)
    m = project.materials["xps-3"]
    skin = next(q for q in a.sheeting if q.id == "W1-SKIN-R")
    assert items["W1-SKIN-R"].mass == pytest.approx(
        skin.outline.area * m.thickness.measured * m.density * 1e-6
    )
    assert items["W1-SKIN-R"].cg[1] == pytest.approx(-items["W1-SKIN-L"].cg[1])


def test_tape_replaces_film(asm):
    project, a = asm
    items = items_by_id(a)
    t = project.settings.tape
    coverage = t.width / (t.width - t.overlap)
    skins = sum(q.outline.area for q in a.sheeting if "-SKIN-" in q.id)
    assert items["COVER-WING"].mass == pytest.approx(skins * t.g_per_dm2 / 1e4 * coverage)
    side = next(q for q in a.fuselage_parts if q.id == "F-SIDE")
    plates = sum(
        q.outline.area for q in a.fuselage_parts if q.id in ("F-BOTTOM", "F-DECK", "F-HATCH")
    )
    assert items["COVER-FUS"].mass == pytest.approx(
        (2 * side.outline.area + plates) * t.g_per_dm2 / 1e4 * coverage
    )


def test_purchased_horns_and_tray(asm):
    project, a = asm
    items = items_by_id(a)
    assert items["C-HORN-E"].mass == 1.0 and items["C-HORN-R"].mass == 1.0
    assert items["C-SERVO-TRAY"].mass == 3.0
    ids = {q.id for q in a.tail_parts}
    assert not ids & {"T-HORN-E", "T-HORN-R", "F-SERVO"}
    elev = next(q for q in a.tail_parts if q.id == "T-ELEV")
    assert len(elev.outline.interiors) == 0  # без прорізу під кабанчик


def test_total_mass_plausible(asm):
    project, a = asm
    total = sum(i.mass for i in a.mass_items())
    assert 100 < total < 300  # XPS 80 см з компонентами
