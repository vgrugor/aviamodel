import pytest
from foam_support import use_purchased_horns

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import build_fuselage, build_tail
from avia.geometry.tail import choose_horn_hole, horn_arm, throw_for_arm


def test_throw_for_arm_inverts_horn_arm():
    h = horn_arm(10, 40, 15)
    assert throw_for_arm(10, 40, h) == pytest.approx(15)


def test_choose_longest_hole_with_enough_throw():
    # плече 10+1.5 дає більше за 15°, 13+1.5 теж, 16+1.5 — ні (для r=10, θ=40)
    hole, arm, throw = choose_horn_hole([10, 13, 16], 3.0, 10, 40, 25)
    assert throw >= 25
    for h in (10, 13, 16):
        if h > hole:
            assert throw_for_arm(10, 40, h + 1.5) < 25
    assert arm == pytest.approx(hole + 1.5)


def test_falls_back_to_shortest_when_none_enough():
    hole, _, throw = choose_horn_hole([20, 25], 3.0, 10, 40, 30)
    assert hole == 20 and throw < 30


def test_tail_uses_chosen_holes(example_dir):
    use_purchased_horns(example_dir)
    project = load_project(example_dir / "project.yaml")
    af = AirfoilLibrary.for_project(project).get(project.spec.wing.root_airfoil)
    fg = build_fuselage(project, af)
    tg = build_tail(project, fg)
    for cs in (tg.stab, tg.fin):
        assert cs.horn_hole in (10, 13, 16)
        assert cs.horn_arm == pytest.approx(cs.horn_hole + cs.thickness / 2)
        assert cs.horn_throw >= cs.throw_deg - 1e-9 or any("найкоротший" in w for w in tg.warnings)
    # точка тяги на кабанчику — на вибраному плечі
    elev = next(r for r in tg.pushrods if r.id == "P-ELEV")
    assert elev.end[2] == pytest.approx(tg.stab_z_bottom - tg.stab.horn_arm)


def test_made_horns_keep_computed_arm(example_dir):
    project = load_project(example_dir / "project.yaml")
    af = AirfoilLibrary.for_project(project).get(project.spec.wing.root_airfoil)
    tg = build_tail(project, build_fuselage(project, af))
    assert tg.stab.horn_hole is None
    assert tg.stab.horn_arm == pytest.approx(horn_arm(10, 40, 15))
