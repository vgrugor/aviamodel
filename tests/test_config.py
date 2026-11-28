from pathlib import Path

import pytest
import yaml

from avia.cli import main
from avia.config import ConfigError, load_project, load_settings


def edit(path: Path, fn) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")


def issues_of(project_path: Path) -> list[str]:
    with pytest.raises(ConfigError) as exc:
        load_project(project_path)
    return [str(i) for i in exc.value.issues]


def test_example_loads(example_dir: Path):
    p = load_project(example_dir / "project.yaml")
    assert p.spec.span == 1500
    assert len(p.spec.wing.panels) == 2
    assert p.materials["balsa-2"].thickness.measured == 2.05
    assert p.components["servo-9g"].mass == 9.0


def test_project_settings_override_merges_with_builtin(example_dir: Path):
    p = load_project(example_dir / "project.yaml")
    assert p.settings.wing.rib_pitch_max == 55  # з settings.yaml проєкту
    assert p.settings.structure.load_factor == 6.0  # вбудоване


def test_builtin_settings_valid():
    s = load_settings(None)
    assert s.criteria.static_margin.min == 0.05


def test_missing_field_reports_path(example_dir: Path):
    edit(example_dir / "project.yaml", lambda d: d["wing"]["panels"][1].pop("tip_chord"))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("wing.panels[1].tip_chord" in m and "обов'язкове" in m for m in msgs)


def test_typo_in_field_name_is_error(example_dir: Path):
    edit(example_dir / "project.yaml", lambda d: d["wing"]["panels"][0].update(dihedal_deg=3))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("wing.panels[0].dihedal_deg" in m and "невідоме поле" in m for m in msgs)


def test_negative_value(example_dir: Path):
    edit(example_dir / "project.yaml", lambda d: d["wing"].update(root_chord=-5))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("wing.root_chord" in m and "більше за 0" in m for m in msgs)


def test_panels_must_sum_to_half_span(example_dir: Path):
    edit(example_dir / "project.yaml", lambda d: d.update(span=1600))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("половині розмаху 800" in m for m in msgs)


def test_unsupported_layout(example_dir: Path):
    edit(example_dir / "project.yaml", lambda d: d["layout"].update(tail="v_tail"))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("ще не підтримується" in m and "v_tail" in m for m in msgs)


def test_unknown_material_reference(example_dir: Path):
    edit(example_dir / "project.yaml", lambda d: d["wing"]["materials"].update(rib="balsa-9"))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("wing.materials.rib" in m and "'balsa-9' не знайдено" in m for m in msgs)


def test_wrong_stock_for_role(example_dir: Path):
    edit(example_dir / "project.yaml", lambda d: d["wing"]["materials"].update(rib="pine-5x3"))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("wing.materials.rib" in m and "потрібен sheet" in m for m in msgs)


def test_wrong_component_kind(example_dir: Path):
    edit(example_dir / "project.yaml", lambda d: d["components"].update(battery="servo-9g"))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("components.battery" in m and "потрібен battery" in m for m in msgs)


def test_material_path_hides_discriminator(example_dir: Path):
    edit(example_dir / "materials.yaml", lambda d: d["materials"][0]["thickness"].pop("measured"))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("materials[0].thickness.measured" in m for m in msgs)


def test_implausible_measured_thickness(example_dir: Path):
    edit(
        example_dir / "materials.yaml",
        lambda d: d["materials"][0]["thickness"].update(measured=3.0),
    )
    msgs = issues_of(example_dir / "project.yaml")
    assert any("більш ніж на 25%" in m for m in msgs)


def test_duplicate_material_id(example_dir: Path):
    edit(example_dir / "materials.yaml", lambda d: d["materials"].append(d["materials"][0]))
    msgs = issues_of(example_dir / "project.yaml")
    assert any("повторюваний id 'balsa-1.5'" in m for m in msgs)


def test_yaml_syntax_error_has_line(example_dir: Path):
    (example_dir / "components.yaml").write_text("components:\n  - id: [oops\n", encoding="utf-8")
    msgs = issues_of(example_dir / "project.yaml")
    assert any("синтаксична помилка YAML" in m and "рядок" in m for m in msgs)


def test_invalid_settings_override(example_dir: Path):
    (example_dir / "settings.yaml").write_text(
        "criteria:\n  vh: {min: 0.7, max: 0.4}\n", encoding="utf-8"
    )
    msgs = issues_of(example_dir / "project.yaml")
    assert any("criteria.vh" in m and "більший за max" in m for m in msgs)


def test_cli_creates_out(example_dir: Path, capsys):
    assert main(["design", str(example_dir / "project.yaml")]) == 0
    assert (example_dir / "out").is_dir()


def test_cli_reports_errors_with_exit_code(example_dir: Path, capsys):
    edit(example_dir / "project.yaml", lambda d: d.pop("span"))
    assert main(["design", str(example_dir / "project.yaml")]) == 2
    err = capsys.readouterr().err
    assert "span" in err and "обов'язкове" in err
