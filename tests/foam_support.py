"""Перетворення прикладу на проєкт foam_wrap з XPS 3 / 4.5 мм (для тестів)."""

from pathlib import Path

import yaml

XPS = [
    {
        "id": "xps-3",
        "kind": "foam",
        "density": 30,
        "stock": "sheet",
        "thickness": {"nominal": 3.0, "measured": 3.0},
        "size": {"length": 1000, "width": 500},
        "grain": "none",
        "laser": {"kerf": 0.2, "fit_clearance": 0.0},
    },
    {
        "id": "xps-4.5",
        "kind": "foam",
        "density": 30,
        "stock": "sheet",
        "thickness": {"nominal": 4.5, "measured": 4.5},
        "size": {"length": 1000, "width": 500},
        "grain": "none",
        "laser": {"kerf": 0.2, "fit_clearance": 0.0},
    },
]


def make_foam_project(d: Path, span: float = 800.0) -> Path:
    """Планер 80 см: центроплан пласкі + вуха V 20°, крило foam_wrap з XPS."""
    m = d / "materials.yaml"
    md = yaml.safe_load(m.read_text(encoding="utf-8"))
    md["materials"] += XPS
    m.write_text(yaml.safe_dump(md, allow_unicode=True), encoding="utf-8")
    p = d / "project.yaml"
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["span"] = span
    data["wing"] = {
        "construction": "foam_wrap",
        "root_chord": 120,
        "root_airfoil": "ag35",
        "panels": [
            {"length": 250, "tip_chord": 115, "dihedral_deg": 0},
            {"length": 150, "tip_chord": 100, "dihedral_deg": 20},
        ],
        "materials": {
            "rib": "xps-4.5",
            "heavy_rib": "xps-4.5",
            "skin": "xps-3",
            "spar_web": "xps-4.5",
        },
    }
    data["fuselage"]["side"] = [
        {"x": -170, "top": 12, "bottom": -16},
        {"x": -80, "top": 14, "bottom": -26},
        {"x": 0, "top": 14, "bottom": -26},
        {"x": 120, "top": 12, "bottom": -20},
        {"x": 445, "top": 5, "bottom": -5},
    ]
    data["fuselage"]["plan"] = [
        {"x": -170, "width": 30},
        {"x": -80, "width": 44},
        {"x": 120, "width": 44},
        {"x": 445, "width": 12},
    ]
    data["tail"]["stabilizer"] = {
        "x_le": 400,
        "root_chord": 70,
        "tip_chord": 50,
        "span": 240,
        "sweep_deg": 5,
    }
    data["tail"]["fin"] = {
        "x_le": 395,
        "root_chord": 75,
        "tip_chord": 45,
        "span": 90,
        "sweep_deg": 25,
    }
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p
