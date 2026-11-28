import json
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import trimesh

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.export.model3d import write_model
from avia.geometry import StripRole
from avia.model3d import assign_steps, build_bodies, find_collisions, step_titles
from avia.sizing import assemble


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    src = Path(__file__).parent.parent / "examples" / "glider"
    project = load_project(src / "project.yaml")
    asm = assemble(project, AirfoilLibrary.for_project(project), 8.4, 4.1)
    return project, asm, build_bodies(asm)


def test_all_bodies_are_closed_solids(built):
    _, _, bodies = built
    for b in bodies:
        assert b.mesh.is_watertight, b.id
        assert b.mesh.volume > 0, b.id


def test_body_count_matches_quantities(built):
    _, asm, bodies = built
    expected = sum(p.quantity for p in asm.parts())
    expected += sum(m.quantity for m in asm.wing.members) + len(asm.tail.pushrods)
    assert len(bodies) == expected


def test_flat_part_volume(built):
    project, asm, bodies = built
    rib = next(p for p in asm.ribs if p.id == "W-R05")
    t = project.materials[rib.material].thickness.measured
    body = next(b for b in bodies if b.id == "W-R05-R")
    assert body.mesh.volume == pytest.approx(rib.outline.area * t, rel=1e-6)


def test_left_is_mirror_of_right(built):
    _, _, bodies = built
    by = {b.id: b for b in bodies}
    for rid in ("W-R07-R", "F-SIDE-R", "W1-SKT-R"):
        r, left = by[rid].mesh.bounds, by[rid[:-1] + "L"].mesh.bounds
        assert left[:, 0] == pytest.approx(r[:, 0])
        assert left[:, 1] == pytest.approx(-r[::-1, 1])
        assert left[:, 2] == pytest.approx(r[:, 2])


def test_example_has_no_collisions(built):
    _, _, bodies = built
    assert find_collisions(bodies) == []


def test_shifted_spar_cap_collides(built):
    project, asm, _ = built
    members = tuple(
        replace(m, start=m.start + [2.0, 0, 0], end=m.end + [2.0, 0, 0])
        if m.panel == 0 and m.role is StripRole.spar_cap_top
        else m
        for m in asm.wing.members
    )
    moved = replace(asm, wing=replace(asm.wing, members=members))
    cols = find_collisions(build_bodies(moved))
    hit = {c.a for c in cols} | {c.b for c in cols}
    assert "W1-spar_cap_top-R" in hit
    assert any(x.startswith("W-R0") for x in hit)


def test_assembly_steps_and_override(built):
    _, _, bodies = built
    steps = assign_steps(bodies)
    assert steps["W-R03-R"] == 1
    assert steps["W1-spar_cap_bottom-R"] < steps["W1-spar_cap_top-R"] < steps["W1-SKT-R"]
    assert steps["F-05"] < steps["T-STAB"] < steps["T-ELEV"]
    over = assign_steps(bodies, [("W-R0*", 4)])
    assert over["W-R03-R"] == 4 and over["W-R12-R"] == 1


def _glb_json(path: Path) -> dict:
    data = path.read_bytes()
    n = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20 : 20 + n])


def test_glb_extras_and_stl(built, tmp_path):
    project, _, bodies = built
    steps = assign_steps(bodies)
    path = write_model(tmp_path, project, bodies, steps, step_titles(), [])
    js = _glb_json(path)
    meta = [m["extras"]["avia"] for m in js["meshes"]]
    assert {m["id"] for m in meta} == {b.id for b in bodies}
    rib = next(m for m in meta if m["id"] == "W-R05-R")
    assert rib["step"] == 1 and rib["kind"] == "rib" and rib["group"] == "wing"
    assert js["scenes"][0]["extras"]["avia"]["units"] == "mm"
    assert "1" in js["scenes"][0]["extras"]["avia"]["steps"]
    scene = trimesh.load(path, force="scene")  # стандартний завантажувач glTF
    assert len(scene.geometry) == len(bodies)
    assert len(list((tmp_path / "stl").glob("*.stl"))) == len(bodies)


def test_design_writes_model(example_dir, capsys):
    assert main(["design", str(example_dir / "project.yaml")]) == 0
    out = capsys.readouterr().out
    assert "✅ колізій немає" in out
    assert (example_dir / "out" / "model.glb").is_file()


def test_wing_sits_on_saddle(built):
    _, asm, bodies = built
    root = next(b for b in bodies if b.id == "W-R00A")
    # корінь крила не нижче верхнього краю фюзеляжу на ПК (ложемент)
    assert root.mesh.bounds[0][2] >= float(asm.fuselage.top_edge(0.0)) - 15
    assert np.isfinite(root.mesh.volume)
