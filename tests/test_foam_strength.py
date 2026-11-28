import math

import pytest
import yaml
from foam_support import make_foam_project, set_airfoil, use_purchased_horns

from avia.airfoil import AirfoilLibrary
from avia.calibration import beam_foam_strength, calibrate
from avia.config import load_project
from avia.geometry import build_wing
from avia.sizing import run_sizing
from avia.structure import check_spar
from avia.structure.foam_box import section, tape_strength, wrinkling_stress


def setup(d, n: float | None = None):
    p = make_foam_project(d)
    set_airfoil(d, "naca2412")
    use_purchased_horns(d)
    if n is not None:
        (d / "settings.yaml").write_text(f"structure:\n  load_factor: {n}\n", encoding="utf-8")
    project = load_project(p)
    return project, build_wing(project, AirfoilLibrary.for_project(project))


def test_material_formulas(example_dir):
    project, _ = setup(example_dir)
    assert wrinkling_stress(2000, 12, 5) == pytest.approx(0.5 * (2000 * 12 * 5) ** (1 / 3))
    assert tape_strength(project) == pytest.approx(40 / (10 * 0.04))  # 100 МПа


def test_section_tape_dominates_stiffness(example_dir):
    project, wing = setup(example_dir)
    st = wing.stations[0]
    ei, z_lo, z_na, z_hi, h = section(project, wing, st)
    assert z_lo < z_na < z_hi and h > 0 and ei > 0
    # без скотчу (модуль → дуже малий) жорсткість різко падає
    soft = project.settings.model_copy(
        update={"tape": project.settings.tape.model_copy(update={"modulus": 1e-6})}
    )
    from dataclasses import replace

    ei_bare, *_ = section(replace(project, settings=soft), wing, st)
    assert ei > 3 * ei_bare


def test_dispatch_and_approx_flag(example_dir):
    project, wing = setup(example_dir)
    chk = check_spar(project, wing, 200)
    assert chk.approx and chk.note and chk.material == "XPS + скотч"
    assert chk.fits and math.isnan(chk.min_rib_web)


def test_margin_scales_with_mass(example_dir):
    project, wing = setup(example_dir)
    a, b = check_spar(project, wing, 200), check_spar(project, wing, 400)
    assert (b.min_margin + 1) == pytest.approx((a.min_margin + 1) / 2, rel=1e-6)


def test_hand_launch_passes_bungee_fails(example_dir):
    project, wing = setup(example_dir, n=3)
    assert check_spar(project, wing, 200).ok
    (example_dir / "settings.yaml").write_text("structure:\n  load_factor: 6\n", encoding="utf-8")
    project6 = load_project(example_dir / "project.yaml")
    assert not check_spar(project6, wing, 200).ok


def test_sizing_runs_and_advises_for_foam(example_dir):
    project, _ = setup(example_dir, n=6)
    r = run_sizing(project, AirfoilLibrary.for_project(project))
    spar = next(c for c in r.criteria if c.key == "spar")
    assert not spar.ok
    assert any("крило з XPS (наближено)" in s and "n = 3–4" in s for s in r.suggestions)


def test_beam_test_formula_and_calibration(example_dir):
    project, _ = setup(example_dir)
    sigma, broke = beam_foam_strength(project, 3.0, 200, 30, 100)
    assert sigma > 0 and not broke
    s2, _ = beam_foam_strength(project, 3.0, 200, 30, 200)
    assert s2 == pytest.approx(2 * sigma)
    (example_dir / "calibration.yaml").write_text(
        yaml.safe_dump(
            {"beam_tests": [{"material": "xps-3", "span": 200, "width": 30, "load": 100}]}
        ),
        encoding="utf-8",
    )
    project = load_project(example_dir / "project.yaml")
    before = run_sizing(project, AirfoilLibrary.for_project(project))
    new, rep = calibrate(project, before)
    assert new.settings.structure.compressive_strength["foam"] == pytest.approx(sigma)
    assert any(a.parameter.startswith("міцність піни") for a in rep.adjustments)
