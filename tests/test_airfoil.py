from pathlib import Path

import numpy as np
import pytest
import yaml

from avia.airfoil import (
    STATIONS,
    Airfoil,
    AirfoilError,
    AirfoilLibrary,
    check_project_airfoils,
    interpolate,
    naca4,
    parse_dat,
)
from avia.config import load_project

LIB = AirfoilLibrary()


def test_naca0009_thickness_and_position():
    t, x = naca4("0009").max_thickness()
    assert t == pytest.approx(0.09, abs=5e-4)
    assert x == pytest.approx(0.30, abs=0.01)
    assert np.allclose(naca4("0009").camber(), 0.0, atol=1e-5)  # 1e-5 хорди = 0.002 мм на 200 мм


def test_sd7037_matches_published():
    # UIUC: SD7037 — 9.2% товщини, 3.0% кривизни
    a = LIB.get("sd7037")
    t, xt = a.max_thickness()
    f, _ = a.max_camber()
    assert t == pytest.approx(0.092, abs=0.001)
    assert 0.25 < xt < 0.32
    assert f == pytest.approx(0.030, abs=0.001)


def test_naca2412_camber():
    # хорда визначається як у XFOIL (найдальша від ЗК точка), тому допуск 0.15% хорди
    f, xf = naca4("2412").max_camber()
    assert f == pytest.approx(0.02, abs=0.0015)
    assert xf == pytest.approx(0.40, abs=0.03)


@pytest.mark.parametrize("name", ["ag35", "ag36", "ag37", "ag38", "sd7037"])
def test_builtin_normalized(name):
    a = LIB.get(name)
    assert a.x[0] == 0 and a.x[-1] == pytest.approx(1.0)
    assert a.upper[0] == pytest.approx(0, abs=1e-9) and a.lower[0] == pytest.approx(0, abs=1e-9)
    assert a.camber()[-1] == pytest.approx(0, abs=1e-6)  # середина ЗК на осі
    assert np.all(a.thickness()[1:-1] > 0)
    assert len(a.x) == STATIONS


def test_normalization_removes_scale_shift_rotation():
    ref = LIB.get("sd7037")
    loop = ref.loop() * 230.0
    ang = np.radians(7.0)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    moved = loop @ rot.T + [40.0, -12.0]
    a = Airfoil.from_loop("moved", moved)
    assert np.allclose(a.upper, ref.upper, atol=2e-4)
    assert np.allclose(a.lower, ref.lower, atol=2e-4)


def test_reversed_loop_is_detected():
    ref = naca4("2412")
    a = Airfoil.from_loop("rev", ref.loop()[::-1])
    assert np.allclose(a.upper, ref.upper, atol=1e-4)


def test_lednicer_equals_selig():
    ref = LIB.get("sd7037")
    up = np.column_stack([ref.x, ref.upper])
    low = np.column_stack([ref.x, ref.lower])
    text = f"TEST\n{len(up)}. {len(low)}.\n\n"
    text += "\n".join(f"{x:.6f} {y:.6f}" for x, y in up) + "\n\n"
    text += "\n".join(f"{x:.6f} {y:.6f}" for x, y in low) + "\n"
    a = parse_dat(text, "led")
    assert np.allclose(a.upper, ref.upper, atol=1e-5)
    assert np.allclose(a.lower, ref.lower, atol=1e-5)


def test_bad_dat_rejected():
    with pytest.raises(AirfoilError):
        parse_dat("JUNK\n1 0\n0 0\n1 0\n", "junk")


def test_interpolation_endpoints_and_midpoint():
    a, b = LIB.get("ag35"), LIB.get("ag38")
    assert interpolate(a, b, 0.0) is a
    assert interpolate(a, b, 1.0) is b
    mid = interpolate(a, b, 0.5)
    assert np.allclose(mid.upper, 0.5 * (a.upper + b.upper))
    assert mid.max_thickness()[0] == pytest.approx(
        0.5 * (a.max_thickness()[0] + b.max_thickness()[0]), abs=0.001
    )
    with pytest.raises(ValueError):
        interpolate(a, b, 1.5)


def test_lookup_case_insensitive_and_project_override(tmp_path: Path):
    (tmp_path / "SD7037.dat").write_text(
        "custom\n" + "\n".join(f"{x} {y}" for x, y in naca4("0009").loop()), encoding="utf-8"
    )
    lib = AirfoilLibrary([tmp_path])
    assert lib.get("sd7037").max_thickness()[0] == pytest.approx(0.09, abs=5e-4)
    assert LIB.get("SD7037").max_thickness()[0] == pytest.approx(0.092, abs=0.001)
    with pytest.raises(KeyError):
        lib.get("nope")


def test_project_unknown_airfoil_reported(example_dir: Path):
    p = example_dir / "project.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["panels"][1]["tip_airfoil"] = "ag99"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    issues = check_project_airfoils(project, AirfoilLibrary.for_project(project))
    assert len(issues) == 1
    assert issues[0].path == "wing.panels[1].tip_airfoil"
    assert "'ag99' не знайдено" in issues[0].message


def test_example_airfoils_resolve(example_dir: Path):
    project = load_project(example_dir / "project.yaml")
    assert check_project_airfoils(project, AirfoilLibrary.for_project(project)) == []
