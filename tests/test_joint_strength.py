"""Міцність стику панелей з ключем (modular-wing/03)."""

import pytest
from foam_support import make_foam_project, set_airfoil

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import build_wing
from avia.structure.joint_keys import check_joint_keys, key_warnings


def build(d, settings: str = ""):
    p = make_foam_project(d)
    set_airfoil(d, "naca2412")
    if settings:
        with (d / "settings.yaml").open("a", encoding="utf-8") as f:
            f.write(settings)
    project = load_project(p)
    return project, build_wing(project, AirfoilLibrary.for_project(project))


def test_check_per_joint_root_double(example_dir):
    project, wing = build(example_dir)
    checks = check_joint_keys(project, wing, 60.0)
    assert [c.key for c in checks] == ["W-KEY0", "W-KEY2"]
    root, brk = checks
    t = project.materials["xps-4.5"].thickness.measured
    assert root.thickness == pytest.approx(2 * t) and brk.thickness == pytest.approx(2 * t)
    assert root.moment > brk.moment > 0  # корінь навантажений найбільше
    assert all(c.margin > 0 for c in checks)
    assert key_warnings(checks) == []


def test_shorter_key_and_heavier_model_reduce_margin(example_dir):
    project, wing = build(example_dir)
    base = check_joint_keys(project, wing, 60.0)[0]
    heavy = check_joint_keys(project, wing, 600.0)[0]
    assert heavy.margin < base.margin
    # у 10 разів важча модель — стик не тримає, попередження з порадами
    worst = check_joint_keys(project, wing, 6000.0)
    warns = key_warnings(worst)
    assert warns and "W-KEY0" in warns[0] and "key_length" in warns[0]


def test_shorter_key_less_bearing(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    import shutil
    from pathlib import Path

    src = Path(__file__).parent.parent / "examples" / "glider"
    for d in (a, b):
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("out"))
    long_ = check_joint_keys(*build(a), 60.0)[0]
    short = check_joint_keys(*build(b, "foam:\n  key_length: 20\n"), 60.0)[0]
    assert short.margin_bearing < long_.margin_bearing


def test_no_keys_no_check(example_dir):
    project, wing = build(example_dir, "foam:\n  key_length: 0\n")
    assert check_joint_keys(project, wing, 60.0) == []
