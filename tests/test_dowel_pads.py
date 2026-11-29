"""Дублер до задньої палички й накладки F-DWL (задача dowel-reinforcement/01)."""

from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.model3d import build_bodies, find_collisions
from avia.sizing import assemble

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module", params=["free800", "glider"])
def asm(request):
    p = load_project(ROOT / "examples" / request.param / "project.yaml")
    return assemble(p, AirfoilLibrary.for_project(p), 5.0, 1.5)


def test_doubler_covers_both_dowels(asm):
    fg = asm.fuselage
    d = asm.project.settings.fuselage.dowel_diameter
    for x, _ in fg.dowels:
        assert fg.doubler_x_end >= x + d / 2 + 10 - 1e-6
        assert fg.wall(x) == pytest.approx(fg.side_t + fg.doubler_t)


def test_pads_around_dowel_holes(asm):
    fg = asm.fuselage
    parts = {q.id: q for q in asm.fuselage_parts}
    fm = asm.project.spec.fuselage.materials
    d = asm.project.settings.fuselage.dowel_diameter
    ft = asm.project.materials[fm.former].thickness.measured
    for k, (x, z) in enumerate(fg.dowels, start=1):
        pad = parts[f"F-DWL{k}"]
        assert pad.quantity == 2 and pad.material == fm.former
        s = float(fg.s(x))
        hole = Point(s, z)
        # отвір співвісний з отворами борту й дублера
        for pid in ("F-SIDE", "F-DBL", pad.id):
            assert not parts[pid].outline.contains(hole), pid
        # навколо отвору — матеріал накладки; верх — врівень з верхнім краєм борту
        assert pad.outline.contains(hole.buffer(d / 2 + 1.0).exterior)
        x0, x1 = float(fg.x_of_s(pad.outline.bounds[0])), float(fg.x_of_s(pad.outline.bounds[2]))
        top = float(np.min(fg.top_edge(np.linspace(x0, x1, 25))))
        assert pad.outline.bounds[3] == pytest.approx(top, abs=0.5)
        assert pad.outline.bounds[3] - z - d / 2 > 3.0  # над отвором — є матеріал
        # не налазить на шпангоути
        for fr in fg.formers:
            sf = float(fg.s(fr.x))
            assert pad.outline.bounds[2] < sf - ft / 2 or pad.outline.bounds[0] > sf + ft / 2


def test_pads_in_3d_without_collisions(asm):
    bodies = build_bodies(asm)
    ids = {b.id for b in bodies}
    assert {"F-DWL1-R", "F-DWL1-L", "F-DWL2-R", "F-DWL2-L"} <= ids
    fus = [b for b in bodies if b.group == "fuselage"]
    assert not find_collisions(fus)
