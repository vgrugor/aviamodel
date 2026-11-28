"""Експорт 3D-моделі: ``model.glb`` для переглядача і STL кожного тіла (ADR-0005).

Контракт із переглядачем — ``extras`` у glTF:
- у кожної сітки: ``avia = {id, part, kind, group, material, step, collisions: [...]}``;
- у сцени: ``avia = {steps: {n: назва}, collisions: [{a, b, volume, depth}], units: "mm"}``.
Координати — мм у системі моделі (X назад, Y праворуч, Z вгору); переглядач сам
переводить їх у систему three.js.
"""

from __future__ import annotations

from pathlib import Path

import trimesh

from ..config import Project
from ..model3d import Body, Collision

COLORS = {
    "balsa": (222, 196, 150, 255),
    "plywood": (176, 130, 84, 255),
    "pine": (230, 200, 120, 255),
    "basswood": (235, 220, 180, 255),
    "carbon": (40, 40, 40, 255),
    "foam": (240, 240, 240, 255),
    "steel": (150, 150, 160, 255),
    "other": (180, 180, 180, 255),
}


def write_model(
    out: Path,
    project: Project,
    bodies: list[Body],
    steps: dict[str, int],
    titles: dict[int, str],
    collisions: list[Collision],
    stl: bool = True,
) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    involved: dict[str, list[str]] = {}
    for c in collisions:
        involved.setdefault(c.a, []).append(c.b)
        involved.setdefault(c.b, []).append(c.a)

    scene = trimesh.Scene()
    for b in bodies:
        mesh = b.mesh.copy()
        kind = project.materials[b.material].kind.value
        mesh.visual.face_colors = COLORS.get(kind, COLORS["other"])
        mesh.metadata["avia"] = {
            "id": b.id,
            "part": b.part,
            "kind": b.kind,
            "group": b.group,
            "material": b.material,
            "step": steps.get(b.id, 0),
            "collisions": involved.get(b.id, []),
        }
        scene.add_geometry(mesh, node_name=b.id, geom_name=b.id)
    scene.metadata["avia"] = {
        "units": "mm",
        "steps": {str(k): v for k, v in sorted(titles.items())},
        "collisions": [
            {"a": c.a, "b": c.b, "volume": round(c.volume, 2), "depth": round(c.depth, 3)}
            for c in collisions
        ],
    }
    path = out / "model.glb"
    path.write_bytes(scene.export(file_type="glb"))

    if stl:
        stl_dir = out / "stl"
        stl_dir.mkdir(exist_ok=True)
        for stale in stl_dir.glob("*.stl"):
            stale.unlink()
        for b in bodies:
            b.mesh.export(stl_dir / f"{b.id}.stl")
    return path
