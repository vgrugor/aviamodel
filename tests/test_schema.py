"""JSON Schema вхідних файлів (задача ui/01)."""

import json
import shutil
from pathlib import Path

import jsonschema
import pytest
import yaml

from avia.cli import main
from avia.config.schema import FILES, MODELINE, all_schemas, schema_filename

ROOT = Path(__file__).parent.parent
EXAMPLES = ["glider", "foam800", "free800"]


@pytest.fixture(scope="module")
def schemas():
    return all_schemas()


def _validator(schema):
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def test_schemas_are_valid_draft_2020_12(schemas):
    assert set(schemas) == set(FILES)
    for schema in schemas.values():
        assert schema["$schema"].endswith("2020-12/schema")
        _validator(schema)


@pytest.mark.parametrize("example", EXAMPLES)
def test_examples_validate(schemas, example):
    base = ROOT / "examples" / example
    for key in FILES:
        path = base / f"{key}.yaml"
        if not path.is_file():
            continue
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        errors = list(_validator(schemas[key]).iter_errors(data))
        assert not errors, (example, key, [e.message for e in errors[:3]])


def test_unknown_field_is_a_schema_error(schemas):
    data = yaml.safe_load((ROOT / "examples/free800/project.yaml").read_text(encoding="utf-8"))
    data["wing"]["root_chrod"] = 120  # описка
    errors = list(_validator(schemas["project"]).iter_errors(data))
    assert any("root_chrod" in e.message for e in errors)


def test_ukrainian_descriptions_and_defaults(schemas):
    st = schemas["settings"]
    wing = st["$defs"]["WingSettings"]["properties"]
    assert "нервюр" in wing["rib_pitch_max"]["description"]
    assert wing["rib_pitch_max"]["default"] == 60
    assert "required" not in st and all("required" not in d for d in st["$defs"].values())
    # заголовків pydantic англійською немає — редактор показує опис
    assert "title" not in wing["rib_pitch_max"]
    assert "розмах" in schemas["project"]["properties"]["span"]["description"].lower()


def test_committed_schemas_are_up_to_date(schemas):
    for key, schema in schemas.items():
        path = ROOT / "schemas" / schema_filename(key)
        assert json.loads(path.read_text(encoding="utf-8")) == schema, (
            f"{path} застаріла — оновіть: uv run avia schema --out schemas"
        )


def test_examples_carry_modeline():
    for example in ("foam800", "free800"):
        first = (ROOT / "examples" / example / "project.yaml").read_text(encoding="utf-8")
        assert first.startswith(MODELINE + "../../schemas/project.schema.json")


def test_schema_command_for_project(tmp_path, capsys):
    dst = tmp_path / "plane"
    shutil.copytree(ROOT / "examples/free800", dst, ignore=shutil.ignore_patterns("out"))
    for f in dst.glob("*.yaml"):  # як новий проєкт користувача — без підказки
        lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
        f.write_text("".join(lines[1:] if lines[0].startswith(MODELINE) else lines))
    assert main(["schema", "--project", str(dst)]) == 0
    assert (dst / ".avia/schema/project.schema.json").is_file()
    first = (dst / "project.yaml").read_text(encoding="utf-8").splitlines()[0]
    assert first == MODELINE + ".avia/schema/project.schema.json"
    before = (dst / "settings.yaml").read_text(encoding="utf-8")
    assert main(["schema", "--project", str(dst)]) == 0  # повторно — без дублювання
    assert (dst / "settings.yaml").read_text(encoding="utf-8") == before
    from avia.config import load_project

    assert load_project(dst / "project.yaml").spec.free_flight  # YAML лишився валідним
