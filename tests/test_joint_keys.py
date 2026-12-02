"""Ключі стику, розрізані ними торцеві нервюри й відкриті вирізи обшивки (modular-wing/02)."""

import math

import pytest
from foam_support import make_foam_project, set_airfoil, use_purchased_horns
from shapely.ops import unary_union

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import StationKind
from avia.model3d import build_bodies, find_collisions
from avia.sizing import assemble


@pytest.fixture
def foam(example_dir):
    p = make_foam_project(example_dir)
    set_airfoil(example_dir, "naca2412")
    use_purchased_horns(example_dir)
    project = load_project(p)
    asm = assemble(project, AirfoilLibrary.for_project(project), 3.0, 1.0)
    return project, asm


def _keys(asm):
    return {q.id: q for q in asm.sheeting if q.id.startswith("W-KEY")}


def test_keys_root_straight_double_and_break_angled(foam):
    project, asm = foam
    fs = project.settings.foam
    keys = _keys(asm)
    assert set(keys) == {"W-KEY0", "W-KEY2"}
    assert all(k.material == "xps-4.5" for k in keys.values())
    # два шари кожного ключа: кореневий — один на обидві половини, зламу — на кожну
    assert keys["W-KEY0"].quantity == 2 and keys["W-KEY2"].quantity == 4
    # корінь плаский — пряма, симетрична, по key_length у кожну половину
    root = keys["W-KEY0"].outline
    minx, _, maxx, _ = root.bounds
    assert minx == pytest.approx(-maxx, abs=0.01)
    assert maxx == pytest.approx(fs.key_length - fs.key_clearance, abs=0.05)
    # злам 20°: плече у вусі нахилене на 20° (верх і низ ключа йдуть уздовж панелі)
    brk = next(s for s in asm.wing.stations if s.kind is StationKind.brk)
    key = keys["W-KEY2"].outline
    from shapely.geometry import LineString

    def top(x):
        return key.intersection(LineString([(x, -100), (x, 100)])).bounds[3]

    x1, x2 = brk.y + 12, brk.y + 24
    assert (top(x2) - top(x1)) / (x2 - x1) == pytest.approx(math.tan(math.radians(20)), abs=0.1)


def test_keys_fill_pockets_without_touching_web(foam):
    project, asm = foam
    fs = project.settings.foam
    webs = unary_union([q.outline for q in asm.sheeting if "-WEB-" in q.id])
    for k in _keys(asm).values():
        assert k.outline.intersection(webs).area < 1e-6
        assert k.outline.distance(webs) == pytest.approx(fs.key_clearance, abs=0.05), k.id


def test_model_with_keys_has_no_collisions(foam):
    _, asm = foam
    bodies = build_bodies(asm)
    ids = {b.id for b in bodies}
    assert {"W-KEY0a", "W-KEY0b", "W-KEY2a-R", "W-KEY2b-R", "W-KEY2a-L", "W-KEY2b-L"} <= ids
    failed: list = []
    assert find_collisions(bodies, failed=failed) == []
    assert failed == []


def test_key_needs_gap_in_end_ribs(foam, monkeypatch):
    """Без проміжку під ключ у торцевих нервюрах ключ у них упирається."""
    from dataclasses import replace

    from avia.parts2d import foam_ribs
    from avia.parts2d.foam_ribs import build_foam_rib_parts

    project, asm = foam
    monkeypatch.setattr(foam_ribs, "key_thickness", lambda *a: 0.5)
    ribs = build_foam_rib_parts(project, asm.wing)
    cols = find_collisions(build_bodies(replace(asm, ribs=ribs)))
    assert any("KEY" in c.a + c.b and "W-R0" in c.a + c.b for c in cols)


def test_end_rib_tabs_sit_in_open_skin_notches(foam, monkeypatch):
    """Виступи торцевих нервюр — у відкритих вирізах від краю обшивки: без вирізів (3D)
    вони впираються в обшивку; у розгортці вирізи забирають площу біля краю."""
    from avia.model3d import bodies as B
    from avia.parts2d import wrap_skin
    from avia.parts2d.wrap_skin import build_wrap_skin_parts

    project, asm = foam
    with_notch = {q.id: q.outline for q in build_wrap_skin_parts(project, asm.wing)}
    monkeypatch.setattr(wrap_skin, "end_notches", lambda *a: [])
    without = {q.id: q.outline for q in build_wrap_skin_parts(project, asm.wing)}
    tab = project.settings.foam.rib_tab_length
    for pid in ("W1-SKIN-R", "W2-SKIN-R"):
        removed = without[pid].area - with_notch[pid].area
        assert removed > 2 * tab * 4.5, pid  # ≥ два вирізи на кожен стик модуля
        # вирізи відкриті: кількість отворів не змінилась
        assert len(with_notch[pid].interiors) == len(without[pid].interiors)

    from avia.parts2d.foam_ribs import tab_ranges

    real = B._tab_slot_boxes

    def only_inner(asm_, sts):
        # лише пази проміжних нервюр — без вирізів під торцеві
        n = sum(len(tab_ranges(asm_.project, asm_.wing, s)) for s in sts[1:-1])
        return real(asm_, sts)[:n]

    monkeypatch.setattr(B, "_tab_slot_boxes", only_inner)
    cols = find_collisions(build_bodies(asm))
    assert any("SKIN" in c.a + c.b and ("W-R00" in c.a + c.b or "W-R05" in c.a + c.b) for c in cols)
