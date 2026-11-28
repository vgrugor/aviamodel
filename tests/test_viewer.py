import base64
import re
from pathlib import Path

import trimesh

from avia.cli import main
from avia.export.viewer import write_viewer


def test_viewer_embeds_model(tmp_path: Path):
    glb = tmp_path / "model.glb"
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box((1, 1, 1)), node_name="X")
    glb.write_bytes(scene.export(file_type="glb"))
    page = write_viewer(tmp_path, glb, "Тест <1>").read_text(encoding="utf-8")
    m = re.search(r'<script id="model" type="application/octet-stream">([^<]+)</script>', page)
    assert m and base64.b64decode(m.group(1)) == glb.read_bytes()
    assert "Тест &lt;1&gt;" in page and "__TITLE__" not in page


def test_viewer_has_all_controls(tmp_path: Path):
    glb = tmp_path / "model.glb"
    glb.write_bytes(trimesh.Scene([trimesh.creation.box()]).export(file_type="glb"))
    page = write_viewer(tmp_path, glb, "t").read_text(encoding="utf-8")
    for el in (
        "step",
        "opacity",
        "explode",
        "showCollisions",
        "clipX",
        "clipY",
        "clipZ",
        "tree",
        "collisions",
    ):
        assert f'id="{el}"' in page, el
    assert "GLTFLoader" in page and "OrbitControls" in page


def test_design_writes_viewer(example_dir, capsys):
    assert main(["design", str(example_dir / "project.yaml")]) == 0
    page = (example_dir / "out" / "viewer.html").read_text(encoding="utf-8")
    m = re.search(r'type="application/octet-stream">([^<]+)<', page)
    assert base64.b64decode(m.group(1)) == (example_dir / "out" / "model.glb").read_bytes()
    assert "переглядач:" in capsys.readouterr().out
