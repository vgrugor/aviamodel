"""Висота кінця крила при склеюванні модулів (modular-wing/04)."""

import numpy as np
import pytest
import yaml
from foam_support import make_foam_project, set_airfoil, use_purchased_horns

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import build_wing
from avia.model3d import build_bodies
from avia.model3d.bodies import _wing_to_model
from avia.parts2d.joint_lift import joint_lifts
from avia.sizing import assemble


def test_break_lift_matches_3d(example_dir):
    p = make_foam_project(example_dir)
    set_airfoil(example_dir, "naca2412")
    use_purchased_horns(example_dir)
    project = load_project(p)
    asm = assemble(project, AirfoilLibrary.for_project(project), 3.0, 1.0)
    (lift,) = joint_lifts(asm.wing)  # корінь плаский — лише злам
    assert lift.angle == pytest.approx(20.0)
    assert (lift.lying, lift.raised, lift.key) == ("W1-R", "W2-R", "W-KEY2")
    inner, outer = asm.wing.panels
    # кінець піднятий на висоту вуха над площиною хорд + глибину нижньої поверхні центроплана
    assert outer.z(1.0) < lift.le < outer.z(1.0) + 0.1 * inner.chord0

    bodies = {b.id: b for b in build_bodies(asm)}
    inv = np.linalg.inv(_wing_to_model(asm))

    def verts(bid):
        m = bodies[bid].mesh.copy()
        m.apply_transform(inv)
        return m.vertices

    n = inner.e_n
    base = verts("W1-SKIN-R") @ n
    tip = verts("W2-SKIN-R")
    # край обшивки на законцівці — у площині станції (перпендикулярно вуху)
    end = tip[np.abs((tip - outer.le_point(1.0)) @ outer.e_s) < 0.3]
    le = end[np.argmin(end[:, 0])]
    assert le @ n - base.min() == pytest.approx(lift.le, abs=0.5)


def test_root_with_dihedral_shown_flat_not(example_dir):
    p = make_foam_project(example_dir)
    set_airfoil(example_dir, "naca2412")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["panels"][0]["dihedral_deg"] = 3
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    lifts = joint_lifts(wing)
    root = next(j for j in lifts if j.joint == "W-R00")
    assert root.angle == pytest.approx(6.0) and (root.lying, root.raised) == ("W1-R", "W1-L")
    # кінець центроплана (250 мм) піднятий на ~250·sin 6°
    assert 250 * np.sin(np.radians(6)) - 1 < root.le < 250 * np.sin(np.radians(6)) + 8
    brk = next(j for j in lifts if j.joint != "W-R00")
    assert brk.angle == pytest.approx(17.0)
