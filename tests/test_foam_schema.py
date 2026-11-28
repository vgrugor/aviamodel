from pathlib import Path

import pytest
import yaml

from avia.config import ConfigError, load_project, load_settings
from avia.config.models import WingConstruction

FOAM_MATERIALS = {
    "rib": "balsa-2",
    "heavy_rib": "balsa-2",
    "skin": "balsa-1.5",
    "spar_web": "balsa-2",
}


def edit(example_dir: Path, fn, components=None) -> Path:
    p = example_dir / "project.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    fn(data)
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    if components:
        c = example_dir / "components.yaml"
        cd = yaml.safe_load(c.read_text(encoding="utf-8"))
        cd["components"] += components
        c.write_text(yaml.safe_dump(cd, allow_unicode=True), encoding="utf-8")
    return p


def to_foam(d):
    d["wing"]["construction"] = "foam_wrap"
    d["wing"]["materials"] = dict(FOAM_MATERIALS)
    for panel in d["wing"]["panels"]:
        panel["twist_deg"] = 0


def errors(path: Path) -> str:
    with pytest.raises(ConfigError) as e:
        load_project(path)
    return str(e.value)


def test_built_up_is_default(example_dir):
    p = load_project(example_dir / "project.yaml")
    assert p.spec.wing.construction is WingConstruction.built_up


def test_foam_wrap_loads_without_strip_materials(example_dir):
    p = load_project(edit(example_dir, to_foam))
    assert p.spec.wing.construction is WingConstruction.foam_wrap
    assert p.spec.wing.materials.spar_cap is None


def test_foam_wrap_requires_skin_and_web(example_dir):
    def fn(d):
        to_foam(d)
        del d["wing"]["materials"]["skin"]

    assert "materials.skin" in errors(edit(example_dir, fn))


def test_built_up_requires_its_materials(example_dir):
    assert "materials.spar_cap" in errors(
        edit(example_dir, lambda d: d["wing"]["materials"].pop("spar_cap"))
    )


def test_foam_wrap_rejects_twist(example_dir):
    def fn(d):
        to_foam(d)
        d["wing"]["panels"][1]["twist_deg"] = -2

    assert "закрутка має бути 0" in errors(edit(example_dir, fn))


def test_foam_wrap_max_two_panels(example_dir):
    def fn(d):
        to_foam(d)
        d["wing"]["panels"] = [
            {"length": 300, "tip_chord": 170},
            {"length": 300, "tip_chord": 150},
            {"length": 150, "tip_chord": 110},
        ]

    assert "не більше 2 панелей" in errors(edit(example_dir, fn))


HORN = {"id": "horn-std", "kind": "horn", "mass": 1.0, "holes": [10, 13, 16]}
TRAY = {"id": "tray-std", "kind": "servo_tray", "mass": 3.0}


def test_purchased_horn_and_tray(example_dir):
    def fn(d):
        del d["tail"]["materials"]["horn"]
        del d["tail"]["materials"]["servo_mount"]
        d["components"]["horn"] = "horn-std"
        d["components"]["servo_tray"] = "tray-std"

    p = load_project(edit(example_dir, fn, [HORN, TRAY]))
    assert p.components["horn-std"].holes == [10, 13, 16]


def test_horn_must_be_made_or_bought_not_both(example_dir):
    def fn(d):
        d["components"]["horn"] = "horn-std"

    assert "рівно одне" in errors(edit(example_dir, fn, [HORN]))


def test_horn_component_needs_holes(example_dir):
    bad = {"id": "horn-std", "kind": "horn", "mass": 1.0}

    def fn(d):
        del d["tail"]["materials"]["horn"]
        d["components"]["horn"] = "horn-std"

    assert "holes" in errors(edit(example_dir, fn, [bad]))


def test_horn_component_kind_checked(example_dir):
    def fn(d):
        del d["tail"]["materials"]["horn"]
        d["components"]["horn"] = "servo-9g"

    assert "потрібен horn" in errors(edit(example_dir, fn))


def test_foam_and_tape_settings_defaults():
    s = load_settings(None)
    assert s.foam.te_glue_width == 12 and s.tape.width == 45
    assert s.structure.compressive_strength["foam"] == 0.25
