"""Схема вільнолітаючої моделі: layout.control (задача free-flight 01)."""

from pathlib import Path

import yaml
from test_foam_schema import edit, errors

from avia.config import load_project
from avia.config.models import ControlMode


def free(d):
    d["layout"]["control"] = "none"


def strip_controls(d):
    free(d)
    del d["components"]
    for key in ("horn", "servo_mount", "pushrod"):
        d["tail"]["materials"].pop(key, None)


def test_rc_is_default(example_dir: Path):
    p = load_project(example_dir / "project.yaml")
    assert p.spec.layout.control is ControlMode.rc
    assert not p.spec.free_flight
    assert p.spec.control_notes == ()
    assert p.spec.components.servos


def test_free_flight_loads_without_controls(example_dir: Path):
    p = load_project(edit(example_dir, strip_controls))
    assert p.spec.free_flight
    assert p.spec.components.servos == []
    assert p.spec.components.receiver is None and p.spec.components.battery is None
    assert p.spec.tail.materials.pushrod is None
    assert p.spec.control_notes == ()


def test_free_flight_ignores_given_controls_with_note(example_dir: Path):
    p = load_project(edit(example_dir, free))
    assert p.spec.free_flight
    # прибрані, щоб решта програми їх не бачила
    assert p.spec.components.servos == []
    assert p.spec.tail.materials.horn is None
    assert p.spec.tail.materials.pushrod is None
    (note,) = p.spec.control_notes
    assert "ігнорується" in note
    assert "components.servos" in note and "tail.materials.pushrod" in note


def test_rc_without_servos_is_a_clear_error(example_dir: Path):
    def fn(d):
        d["components"]["servos"] = []
        del d["components"]["battery"]

    msg = errors(edit(example_dir, fn))
    assert "layout.control: rc" in msg
    assert "components.servos" in msg and "components.battery" in msg


def test_rc_without_pushrod_is_an_error(example_dir: Path):
    def fn(d):
        del d["tail"]["materials"]["pushrod"]

    assert "tail.materials.pushrod" in errors(edit(example_dir, fn))


def test_unknown_control_mode_is_rejected(example_dir: Path):
    def fn(d):
        d["layout"]["control"] = "autopilot"

    assert "control" in errors(edit(example_dir, fn))


def test_foam800_unchanged():
    root = Path(__file__).parent.parent / "examples" / "foam800"
    p = load_project(root / "project.yaml")
    assert p.spec.layout.control is ControlMode.rc
    assert yaml.safe_load((root / "project.yaml").read_text())["components"]["servos"]
