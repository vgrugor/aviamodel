import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.geometry import build_wing
from avia.structure import cap_stress, check_spar, elliptic_shape, propose_caps, shear_moment


def load(example_dir: Path, edit=None):
    p = example_dir / "project.yaml"
    if edit:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        edit(data)
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    return project, build_wing(project, AirfoilLibrary.for_project(project))


def test_uniform_load_cantilever():
    s, q = 750.0, 0.02  # Н/мм
    y, v, m = shear_moment(lambda yy: np.full_like(yy, q), s)
    assert v[0] == pytest.approx(q * s, rel=1e-6)
    assert m[0] == pytest.approx(q * s**2 / 2, rel=1e-6)
    mid = len(y) // 2
    assert m[mid] == pytest.approx(q * (s - y[mid]) ** 2 / 2, rel=1e-4)
    assert v[-1] == 0 and m[-1] == 0


def test_elliptic_shape_normalized_and_root_moment():
    s = 750.0
    shape = elliptic_shape(s)
    y, v, m = shear_moment(shape, s, n=20001)
    assert v[0] == pytest.approx(1.0, rel=1e-3)
    # центр тиску чверті еліпса — на 4s/(3π) від кореня
    assert m[0] == pytest.approx(4 * s / (3 * math.pi), rel=2e-3)


def test_cap_stress_formula():
    w, h, d, moment = 5.0, 3.0, 10.0, 4000.0
    inertia = 2 * (w * h**3 / 12 + w * h * (d / 2) ** 2)
    assert cap_stress(moment, d, w, h) == pytest.approx(moment * (d / 2 + h / 2) / inertia)


def test_stress_scales_with_mass(example_dir):
    project, wing = load(example_dir)
    a = check_spar(project, wing, 400.0)
    b = check_spar(project, wing, 800.0)
    assert b.stations[0].stress == pytest.approx(2 * a.stations[0].stress)
    assert b.lift == pytest.approx(2 * a.lift)
    assert a.lift == pytest.approx(project.settings.structure.load_factor * 0.4 * 9.80665)


def test_margin_definition(example_dir):
    project, wing = load(example_dir)
    chk = check_spar(project, wing, 450.0)
    st = project.settings.structure
    root = chk.stations[0]
    allow = st.compressive_strength["carbon"]
    assert root.margin == pytest.approx(allow / (root.stress * st.safety_factor) - 1)
    assert chk.min_margin_y == 0.0  # найбільший момент — на корені
    assert chk.ok


def test_pine_caps_fail_and_carbon_proposed(example_dir):
    project, wing = load(example_dir, lambda d: d["wing"]["materials"].update(spar_cap="pine-5x3"))
    chk = check_spar(project, wing, 450.0)
    assert not chk.ok
    assert chk.min_margin < 0 and not chk.fits
    options = propose_caps(project, wing, 450.0)
    ids = [o[0] for o in options]
    assert ids[0] == "carbon-3x1"  # найлегша з тих, що проходять
    assert "pine-5x3" not in ids
    assert [o[2] for o in options] == sorted(o[2] for o in options)


def test_web_only_on_center_panel(example_dir):
    project, wing = load(example_dir)
    chk = check_spar(project, wing, 450.0)
    y_break = wing.panels[0].y1
    for s in chk.stations:
        if s.y > y_break + 1e-9:
            assert s.web_shear is None
    assert chk.stations[0].web_shear > 0


def test_unknown_strength_kind_warns(example_dir):
    m = example_dir / "materials.yaml"
    data = yaml.safe_load(m.read_text(encoding="utf-8"))
    data["materials"].append(
        {
            "id": "steel-3x1",
            "kind": "steel",
            "density": 7800,
            "stock": "strip",
            "section": {"width": 3, "height": 1},
            "length": 1000,
        }
    )
    m.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project, wing = load(example_dir)
    chk = check_spar(project, wing, 450.0, cap_material="steel-3x1")
    assert any("немає міцності" in w for w in chk.warnings)
    # без міцності матеріалу міцність не доведено — не можна показувати ✅
    assert not chk.ok and chk.min_margin < 0


def test_design_reports_spar(example_dir, capsys):
    assert main(["design", str(example_dir / "project.yaml")]) == 0
    out = capsys.readouterr().out
    assert "лонжерон carbon-3x1" in out and "✅ Міцність лонжерона" in out
