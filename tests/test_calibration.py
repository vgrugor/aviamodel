import html
from pathlib import Path

import pytest
import yaml

from avia.airfoil import AirfoilLibrary
from avia.calibration import calibrate
from avia.cli import main
from avia.config import ConfigError, load_project
from avia.parts2d.comb import TAB_WIDTH
from avia.sizing import run_sizing


def setup(example_dir: Path, calib: dict):
    (example_dir / "calibration.yaml").write_text(
        yaml.safe_dump(calib, allow_unicode=True), encoding="utf-8"
    )
    project = load_project(example_dir / "project.yaml")
    before = run_sizing(project, AirfoilLibrary.for_project(project))
    return project, before, *calibrate(project, before)


def adj(report, name):
    return next(a for a in report.adjustments if a.parameter.startswith(name))


def test_no_calibration_file_is_noop(example_dir):
    project = load_project(example_dir / "project.yaml")
    assert project.calibration is None


def test_comb_sets_clearance_and_kerf(example_dir):
    _, _, new, rep = setup(
        example_dir, {"comb": [{"material": "balsa-2", "best_clearance": 0.1, "tab_width": 9.9}]}
    )
    m = new.materials["balsa-2"]
    assert m.laser.fit_clearance == 0.1
    assert m.laser.kerf == pytest.approx(0.12 + (TAB_WIDTH - 9.9))
    assert adj(rep, "balsa-2: kerf").after == pytest.approx(m.laser.kerf)


def test_comb_affects_slot_width(example_dir):
    project, before, new, _ = setup(
        example_dir, {"comb": [{"material": "balsa-2", "best_clearance": 0.2}]}
    )
    after = run_sizing(new, AirfoilLibrary.for_project(new))
    assert after.state.assembly.ribs[5].outline.area < before.state.assembly.ribs[5].outline.area


def test_weighed_parts_scale_density(example_dir):
    project, before, new, rep = setup(
        example_dir, {"weighed": [{"parts": ["W-R05"], "count": 2, "mass": 1.0}]}
    )
    cmp = next(c for c in rep.comparisons if "W-R05" in c.item)
    ratio = 1.0 / cmp.predicted
    assert new.materials["balsa-2"].density == pytest.approx(
        project.materials["balsa-2"].density * ratio
    )
    assert cmp.error == pytest.approx((cmp.predicted - 1.0) / 1.0)


def test_mixed_material_weighing_does_not_change_density(example_dir):
    project, _, new, rep = setup(
        example_dir, {"weighed": [{"parts": ["W-R0*"], "count": 2, "mass": 3.0}]}
    )
    assert new.materials["balsa-2"].density == project.materials["balsa-2"].density
    assert any("різні матеріали" in n for n in rep.notes)


def test_assembly_sets_glue_factor(example_dir):
    project, before, new, rep = setup(
        example_dir, {"assemblies": [{"name": "крило", "groups": ["wing"], "mass": 130}]}
    )
    wood = sum(i.mass for i in before.state.balance.items if i.group == "wing")
    assert new.settings.build.glue_factor == pytest.approx(130 / wood - 1)
    cmp = next(c for c in rep.comparisons if "крило" in c.item)
    assert cmp.predicted == pytest.approx(wood * (1 + project.settings.build.glue_factor))


def test_model_mass_sets_covering_and_reruns_closer(example_dir):
    project, before, new, rep = setup(
        example_dir, {"model": {"mass": 440, "ballast": 25, "cg_x": 59}}
    )
    assert new.settings.build.covering_g_per_dm2 > project.settings.build.covering_g_per_dm2
    after = run_sizing(new, AirfoilLibrary.for_project(new))
    no_ballast = after.state.balance.mass - after.state.balance.ballast
    assert no_ballast == pytest.approx(440 - 25, rel=0.03)  # перерахунок близький до факту
    assert any("ЦТ готової моделі" in c.item for c in rep.comparisons)


def test_flight_cg_shifts_np_bias(example_dir):
    project, before, new, rep = setup(example_dir, {"flight": {"cg_x": 65}})
    mac = before.state.aero.wing.mac
    x_pred = float(before.state.balance.cg[0])
    assert new.settings.aero.np_bias == pytest.approx(
        project.settings.aero.np_bias - (65 - x_pred) / mac
    )
    after = run_sizing(new, AirfoilLibrary.for_project(new))
    assert float(after.state.balance.cg[0]) == pytest.approx(65, abs=1.5)


def test_unknown_comb_material_rejected(example_dir):
    (example_dir / "calibration.yaml").write_text("comb:\n  - material: nope\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="'nope' не знайдено"):
        load_project(example_dir / "project.yaml")


def test_example_calibration_file_valid_and_reported(example_dir, capsys):
    src = example_dir / "calibration.example.yaml"
    (example_dir / "calibration.yaml").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    assert main(["design", str(example_dir / "project.yaml")]) in (0, 3)
    out = capsys.readouterr().out
    assert "калібрування:" in out and "густина" in out
    page = html.unescape((example_dir / "out" / "report.html").read_text(encoding="utf-8"))
    assert 'id="calibration"' in page and "Похибка" in page and "Прогноз" in page
