import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from shapely.geometry import Point, Polygon

from avia.airfoil import AirfoilLibrary
from avia.config import ConfigError, load_project
from avia.geometry import FormerKind, build_fuselage
from avia.geometry.fuselage import saddle_curve
from avia.parts2d import build_fuselage_parts, thin_web_warnings
from avia.parts2d.fuselage import tab_height


def setup(example_dir: Path, edit=None, inc_w=3.0, inc_t=1.0):
    p = example_dir / "project.yaml"
    if edit:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        edit(data)
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    af = AirfoilLibrary.for_project(project).get(project.spec.wing.root_airfoil)
    fg = build_fuselage(project, af, inc_w, inc_t)
    parts = {q.id: q for q in build_fuselage_parts(project, fg)}
    return project, af, fg, parts


@pytest.fixture
def fus(example_dir):
    return setup(example_dir)


def slots(part):
    return [
        Polygon(r) for r in part.outline.interiors if Polygon(r).area > 0 and len(r.coords) == 5
    ]


def test_every_former_tab_has_matching_slot(fus):
    project, _, fg, parts = fus
    ft = project.materials["ply-3"].thickness.measured
    for pid, mat in (("F-SIDE", "balsa-3"), ("F-DBL", "ply-1.5")):
        part = parts[pid]
        cl = project.materials[mat].laser.fit_clearance
        expected = [
            i for i, fr in enumerate(fg.formers) if pid == "F-SIDE" or fr.x <= fg.doubler_x_end
        ]
        found = slots(part)
        assert len(found) == len(expected), pid
        for i in expected:
            fr = fg.formers[i]
            th = tab_height(fg, project, i)
            sc = float(fg.s(fr.x))
            zc = 0.5 * (fr.z_top + fr.z_bottom)
            slot = next(s for s in found if s.contains(Point(sc, zc)))
            minx, miny, maxx, maxy = slot.bounds
            assert maxx - minx == pytest.approx(ft + cl, abs=1e-6)  # шип = товщина шпангоута
            assert maxy - miny == pytest.approx(th + cl, abs=1e-6)


def test_former_tab_length_equals_wall(fus):
    project, _, fg, parts = fus
    for fr in fg.formers:
        part = parts[fr.id]
        minx, _, maxx, _ = part.outline.bounds
        assert maxx - minx == pytest.approx(fr.inner_width + 2 * fr.wall, abs=1e-6)
        assert fr.inner_width + 2 * fr.wall == pytest.approx(float(fg.width(fr.x)), abs=1e-6)


def test_saddle_matches_root_airfoil_at_incidence(fus):
    project, af, fg, _ = fus
    c = project.spec.wing.root_chord
    curve = saddle_curve(af, c, 3.0, float(fg.top(0.0)))
    xs = np.linspace(curve[:, 0].min() + 1, curve[:, 0].max() - 1, 50)
    order = np.argsort(curve[:, 0])
    expected = np.interp(xs, curve[order, 0], curve[order, 1])
    assert np.allclose(fg.top_edge(xs), expected, atol=0.05)
    # кут установки: низ ЗК нижче ПК на c·sin(i) (плюс половина товщини ЗК)
    i = math.radians(3.0)
    te_drop = float(fg.top(0.0)) - curve[np.argmax(curve[:, 0]), 1]
    v_te = af.lower[-1] * c
    assert te_drop == pytest.approx(c * math.sin(i) - v_te * math.cos(i), abs=1e-3)


def test_stab_seat_slope(fus):
    _, _, fg, _ = fus
    x0, x1 = fg.stab_x0 + 1, fg.stab_x1 - 1
    slope = (float(fg.top_edge(x1)) - float(fg.top_edge(x0))) / (x1 - x0)
    assert slope == pytest.approx(-math.tan(math.radians(1.0)), abs=1e-6)


def test_side_unroll_follows_plan_taper(fus):
    _, _, fg, parts = fus
    x = fg.grid
    y = 0.5 * fg.width(x) - 0.5 * fg.side_t
    expected = np.sum(np.hypot(np.diff(x), np.diff(y)))
    assert float(fg.s(fg.x_end) - fg.s(fg.x_nose)) == pytest.approx(expected)
    assert expected > fg.x_end - fg.x_nose  # борт довший за проєкцію, бо звужується
    minx, _, maxx, _ = parts["F-SIDE"].outline.bounds
    assert maxx - minx == pytest.approx(expected, abs=0.01)


def test_former_stations(fus):
    project, _, fg, _ = fus
    kinds = [f.kind for f in fg.formers]
    assert kinds[:5] == [
        FormerKind.nose,
        FormerKind.ballast,
        FormerKind.servo,
        FormerKind.wing_le,
        FormerKind.wing_te,
    ]
    assert kinds[-1] is FormerKind.tail
    aft = [f.x for f in fg.formers if f.x >= project.spec.wing.root_chord - 1e-9]
    assert np.all(np.diff(aft) <= project.settings.fuselage.former_pitch_max + 1e-9)
    assert fg.formers[-1].inner_width >= project.settings.fuselage.former_min_inner_width - 1e-9


def test_zones_ordered_and_between_formers(fus):
    _, _, fg, _ = fus
    kinds = [z.kind for z in fg.zones]
    assert kinds == ["ballast", "battery", "servo", "receiver"]
    for a, b in zip(fg.zones, fg.zones[1:], strict=False):
        assert a.x0 < a.x1 <= b.x0


def test_no_thin_webs_in_sides(fus):
    project, _, _, parts = fus
    mw = project.settings.parts.min_web
    for pid in ("F-SIDE", "F-DBL"):
        assert thin_web_warnings(parts[pid], mw) == []


def test_plates_follow_width(fus):
    _, _, fg, parts = fus
    _, miny, _, maxy = parts["F-BOTTOM"].outline.bounds
    assert maxy - miny == pytest.approx(float(fg.width(fg.grid).max()), abs=0.01)
    assert parts["F-BOTTOM"].grain_deg == 90.0  # днище з поперечними волокнами


def test_dowel_holes_in_sides(fus):
    project, _, fg, parts = fus
    d = project.settings.fuselage.dowel_diameter + project.materials["balsa-3"].laser.fit_clearance
    holes = [Polygon(r) for r in parts["F-SIDE"].outline.interiors if len(r.coords) > 5]
    assert len(holes) == 2
    for h in holes:
        minx, _, maxx, _ = h.bounds
        assert maxx - minx == pytest.approx(d, abs=0.01)


def test_fuselage_under_elevator_warns(example_dir):
    _, _, fg, _ = setup(example_dir, lambda d: d["tail"]["stabilizer"].update(x_le=700))
    assert any("заходить під руль висоти" in w for w in fg.warnings)


def test_stab_seat_clipped_at_fuselage_end(fus):
    _, _, fg, _ = fus
    assert fg.stab_x1 == fg.x_end
    assert not fg.warnings


def test_side_plan_mismatch_rejected(example_dir):
    p = example_dir / "project.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["fuselage"]["plan"][-1]["x"] = 900
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ConfigError, match="тих самих x"):
        load_project(p)


@pytest.mark.parametrize("inc_w", [3.0, 8.0])
def test_no_step_behind_wing_te(example_dir, inc_w):
    """За ЗК крила верх борту продовжується від висоти ЗК (без сходинки й «провалу» над
    задньою частиною крила) і плавно йде до площадки стабілізатора, не вище за профіль."""
    project, af, fg, _ = setup(example_dir, inc_w=inc_w)
    chord = project.spec.wing.root_chord
    sad = saddle_curve(af, chord, inc_w, float(fg.top(0.0)))
    x_te = float(sad[:, 0].max())
    z_te = float(sad[np.argmax(sad[:, 0]), 1])
    assert float(fg.top_edge(x_te + 0.5)) == pytest.approx(z_te, abs=0.3)
    xs = np.linspace(x_te + 0.5, fg.stab_x0 - 0.5, 50)
    edge = fg.top_edge(xs)
    assert np.all(edge <= fg.top(xs) + 1e-9)
    assert np.all(np.diff(edge) > -0.5)  # без різких перепадів униз
    assert np.all(np.abs(np.diff(edge)) < 1.0)  # і вгору


def test_no_servo_former_when_battery_does_not_fit_before_it(example_dir):
    comps = example_dir / "components.yaml"
    data = yaml.safe_load(comps.read_text(encoding="utf-8"))
    bat = next(c for c in data["components"] if c["kind"] == "battery")
    bat["size"]["x"] = 240  # довший за відсік між шпангоутами баласту й серво (~227 мм)
    comps.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    _, _, fg, _ = setup(example_dir)
    assert not any(f.kind is FormerKind.servo for f in fg.formers)
    battery = next(z for z in fg.zones if z.kind == "battery")
    assert battery.x1 - battery.x0 >= 240  # акумулятор і серво в одному відсіку до ПК крила
