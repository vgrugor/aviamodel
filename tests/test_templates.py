"""Новий проєкт із шаблону (задача ui/06)."""

import json
import threading
import urllib.request
from pathlib import Path

import pytest

from avia.airfoil.xfoil import XfoilNotFound, find_xfoil
from avia.cli import main
from avia.config import load_project
from avia.config.schema import MODELINE
from avia.templates import TEMPLATES, NewProjectError, create_project, template_files
from avia.ui import make_server

ROOT = Path(__file__).parent.parent


def test_only_xps_templates():
    assert set(TEMPLATES) == {"xps-rc", "xps-free"}
    assert not any("бальз" in t.title.lower() or t.example == "glider" for t in TEMPLATES.values())


@pytest.mark.parametrize("key", list(TEMPLATES))
def test_templates_match_examples(key):
    """Шаблони — копії прикладів без рядка-підказки схеми: не розходяться."""
    example = ROOT / "examples" / TEMPLATES[key].example
    files = template_files(key)
    assert set(files) == {p.name for p in example.glob("*.yaml")}
    for name, text in files.items():
        lines = (example / name).read_text(encoding="utf-8").splitlines(keepends=True)
        expected = "".join(ln for ln in lines if not ln.startswith(MODELINE))
        assert text == expected, f"{key}/{name} розійшовся з examples — оновіть шаблон"


@pytest.mark.parametrize("key", list(TEMPLATES))
def test_create_project(tmp_path, key):
    path = create_project(tmp_path / "plane", key, "Мій планер")
    project = load_project(path)
    assert project.spec.name == "Мій планер"
    assert project.spec.free_flight is (key == "xps-free")
    first = path.read_text(encoding="utf-8").splitlines()[0]
    assert first == MODELINE + ".avia/schema/project.schema.json"
    assert (path.parent / ".avia/schema/settings.schema.json").is_file()
    # коментарі шаблону на місці
    assert "# Одиниці: мм, г, градуси" in path.read_text(encoding="utf-8")


def test_existing_folder_is_not_overwritten(tmp_path):
    dest = tmp_path / "plane"
    dest.mkdir()
    (dest / "project.yaml").write_text("мої дані")
    with pytest.raises(NewProjectError, match="не порожня"):
        create_project(dest, "xps-free")
    assert (dest / "project.yaml").read_text() == "мої дані"
    with pytest.raises(NewProjectError, match="невідомий шаблон"):
        create_project(tmp_path / "x", "balsa")


def test_cli_new(tmp_path, capsys):
    assert main(["new", "--list"]) == 0
    assert "xps-free" in capsys.readouterr().out
    assert main(["new", str(tmp_path / "p"), "--template", "xps-rc", "--name", "Р"]) == 0
    assert load_project(tmp_path / "p/project.yaml").spec.name == "Р"
    assert main(["new", str(tmp_path / "p")]) == 2  # вже існує


@pytest.mark.xfoil
@pytest.mark.parametrize("key", list(TEMPLATES))
def test_templates_pass_design(tmp_path, key):
    try:
        find_xfoil()
    except XfoilNotFound:
        pytest.skip("XFOIL не встановлено")
    path = create_project(tmp_path / key, key)
    assert main(["design", str(path)]) == 0


def test_ui_new_project_switches(tmp_path):
    start = create_project(tmp_path / "first", "xps-rc")
    srv = make_server(start.parent, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        info = json.loads(urllib.request.urlopen(base + "/api/templates").read())
        assert [t["key"] for t in info["templates"]] == ["xps-rc", "xps-free"]
        assert info["parent"] == str(tmp_path.resolve())
        req = urllib.request.Request(
            base + "/api/new",
            data=json.dumps({"template": "xps-free", "name": "Другий", "dir": "second"}).encode(),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        body = json.loads(urllib.request.urlopen(req).read())
        assert body["dir"] == str((tmp_path / "second").resolve())  # відносна — поруч із поточним
        project = json.loads(urllib.request.urlopen(base + "/api/project").read())
        assert project["name"] == "Другий" and project["valid"]
    finally:
        srv.shutdown()
        srv.server_close()
