"""Оперення вільнолітаючої моделі: суцільні поверхні без рулів, кабанчиків, серво й тяг
(задача free-flight 02)."""

from pathlib import Path

import pytest
from shapely.geometry import Polygon
from test_foam_schema import edit
from test_free_flight_schema import strip_controls
from test_tail import setup

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.config.models import WingConstruction
from avia.mass.model import component_items, tail_items
from avia.model3d import assign_steps, build_bodies, find_collisions, step_titles
from avia.sizing import assemble

CONTROL_IDS = ("T-ELEV", "T-RUDDER", "T-HORN", "F-SERVO", "P-")


@pytest.fixture
def free_tail(example_dir: Path):
    return setup(example_dir, strip_controls)


def test_solid_surfaces_without_controls(free_tail):
    _, _, tg, parts = free_tail
    assert not tg.controlled and not tg.stab.controlled and not tg.fin.controlled
    assert tg.pushrods == () and tg.servo_tray_x is None
    assert set(parts) == {"T-STAB", "T-FIN"}
    # стабілізатор — уся трапеція мінус паз під кіль; без міток петель і скосу
    stab = parts["T-STAB"]
    assert stab.outline.area == pytest.approx(
        tg.stab.outline.area - tg.fin.thickness * sum(b - a for a, b in tg.fin_tabs), rel=0.05
    )
    assert stab.outline.bounds[2] == pytest.approx(tg.stab.outline.bounds[2])
    # кіль — повний контур до ЗК, шип у паз стабілізатора
    assert parts["T-FIN"].outline.bounds[2] == pytest.approx(tg.fin.outline.bounds[2])
    assert parts["T-FIN"].outline.bounds[1] < 0


def test_two_short_fin_tabs_leave_stab_bridges(free_tail):
    """Два короткі шипи кіля на ¼ і ¾ спільної хорди: між пазами й кромками стабілізатор
    суцільний (паз уздовж усієї хорди лишав дві перемички по min_web — ламався)."""
    project, _, tg, parts = free_tail
    s, f = project.spec.tail.stabilizer, project.spec.tail.fin
    length = project.settings.tail.fin_tab_length
    lo, hi = max(s.x_le, f.x_le), min(s.x_le + s.root_chord, f.x_le + f.root_chord)
    assert len(tg.fin_tabs) == 2
    (a0, a1), (b0, b1) = tg.fin_tabs
    assert a1 - a0 == pytest.approx(length) and b1 - b0 == pytest.approx(length)
    assert lo < a0 < a1 < b0 < b1 < hi
    # суцільний стабілізатор уздовж осі — понад половину спільної хорди
    assert (hi - lo) - 2 * length > 0.5 * (hi - lo)
    for x0, x1 in tg.fin_tabs:  # шип кіля навпроти кожного паза
        under = parts["T-FIN"].outline.intersection(
            Polygon([(x0 - 5, -1), (x1 + 5, -1), (x1 + 5, -0.5), (x0 - 5, -0.5)])
        )
        assert under.bounds[0] == pytest.approx(x0) and under.bounds[2] == pytest.approx(x1)


def test_rc_tail_unchanged(example_dir: Path):
    _, _, tg, parts = setup(example_dir)
    assert tg.controlled
    assert {"T-STAB", "T-ELEV", "T-FIN", "T-RUDDER"} <= set(parts)
    assert len(tg.pushrods) == 2


def test_tail_mass_has_no_control_items(free_tail):
    project, fg, tg, parts = free_tail
    items = tail_items(project, fg, tg, list(parts.values()))
    assert {i.id for i in items} == {"T-STAB", "T-FIN"}
    assert component_items(project, fg, tg) == []


def test_free_flight_bodies_and_steps(example_dir: Path):
    project = load_project(edit(example_dir, strip_controls))
    asm = assemble(project, AirfoilLibrary.for_project(project), 3.0, 1.0)
    bodies = build_bodies(asm)
    ids = {b.id for b in bodies}
    assert {"T-STAB", "T-FIN"} <= ids
    assert not any(i.startswith(CONTROL_IDS) for i in ids)
    assert not [c for c in find_collisions(bodies) if c.a.startswith("T-") or c.b.startswith("T-")]

    steps = assign_steps(bodies, free_flight=True)
    titles = step_titles(free_flight=True)
    # без порожніх кроків: кожен крок має тіла, нумерація суцільна
    assert set(steps.values()) == set(titles) == set(range(1, len(titles) + 1))
    assert not any("Рулі" in t or "Тяги" in t or "серво" in t for t in titles.values())


def test_rc_steps_unchanged():
    assert len(step_titles()) == 11
    assert (
        len(step_titles(construction=WingConstruction.foam_wrap)) == 10
    )  # + склеювання модулів, фіксатор крила
