import csv
from collections import Counter

import ezdxf
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.export.bom import cut_list, stock_plan
from avia.nesting import split_for_sheet
from avia.nesting.layout import nest
from avia.sizing import assemble


@pytest.fixture
def laid_out(example_dir):
    project = load_project(example_dir / "project.yaml")
    asm = assemble(project, AirfoilLibrary.for_project(project), 3.0, 1.0)
    pieces = []
    for part in asm.parts():
        m = project.materials[part.material]
        pieces += split_for_sheet(
            part,
            m,
            project.spec.laser.bed,
            3.0,
            project.settings.parts.min_web,
            project.settings.nesting.part_spacing,
        )
    return project, asm, pieces, nest(project, pieces)


def test_every_copy_placed_once(laid_out):
    _, _, pieces, sheets = laid_out
    placed = Counter(p.id for s in sheets for p in s.parts)
    assert placed == Counter({p.id: p.quantity for p in pieces})


def test_parts_inside_zone_and_not_overlapping(laid_out):
    project, _, _, sheets = laid_out
    ns = project.settings.nesting
    for s in sheets:
        zone = box(
            ns.sheet_margin, ns.sheet_margin, s.width - ns.sheet_margin, s.height - ns.sheet_margin
        )
        cuts = [p.cut_outline(s.kerf) for p in s.parts]
        for c in cuts:
            assert zone.buffer(1e-6).contains(c), s.name
        for i, a in enumerate(cuts):
            for b in cuts[i + 1 :]:
                assert a.distance(b) >= ns.part_spacing - 1e-6 or not a.intersects(b), s.name
                assert a.intersection(b).area < 1e-9, s.name


def test_grain_follows_sheet(laid_out):
    project, _, _, sheets = laid_out
    for s in sheets:
        m = project.materials[s.material]
        if m.grain == "none":
            continue
        want = 0.0 if m.grain == "length" else 90.0
        for p in s.parts:
            if p.grain_deg is not None:
                assert p.grain_deg % 180 == pytest.approx(want), (s.name, p.id)


def test_ribs_grain_along_chord(laid_out):
    _, _, _, sheets = laid_out
    rib = next(p for s in sheets for p in s.parts if p.id == "W-R05")
    minx, miny, maxx, maxy = rib.outline.bounds
    assert maxx - minx > maxy - miny  # хорда вздовж X листа = вздовж волокон


def test_long_sheet_cut_in_laser_passes(laid_out):
    project, _, _, sheets = laid_out
    balsa = [s for s in sheets if s.material == "balsa-2"]
    bed = project.spec.laser.bed.x
    assert {s.segment for s in balsa} <= {"a", "b"}
    for s in balsa:
        expected = bed if s.segment == "a" else project.materials["balsa-2"].size.length - bed
        assert s.width == pytest.approx(expected)
        assert s.offset == (0.0 if s.segment == "a" else bed)
    ply = [s for s in sheets if s.material == "ply-3"]
    assert all(s.segment == "" for s in ply)  # лист 600 = поле лазера


def test_cut_list_and_stock_plan(laid_out):
    project, asm, _, _ = laid_out
    items = cut_list(asm.wing, asm.tail)
    assert {i.id for i in items} >= {m.id for m in asm.wing.members} | {"P-ELEV", "P-RUDDER"}
    plan = stock_plan(project, items)
    caps = [i for i in items if i.material == "carbon-3x1"]
    pieces = sum(i.quantity for i in caps)
    assert sum(len(b) for b in plan["carbon-3x1"]) == pieces
    total = sum(i.length * i.quantity for i in caps)
    assert len(plan["carbon-3x1"]) >= total / project.materials["carbon-3x1"].length


def test_design_writes_sheets_and_bom(example_dir):
    assert main(["design", str(example_dir / "project.yaml")]) == 0
    out = example_dir / "out"
    sheets = sorted((out / "sheets").glob("*.dxf"))
    assert sheets and all(p.stem.split("-")[0] in ("balsa", "ply") for p in sheets)
    doc = ezdxf.readfile(sheets[0])
    assert len([e for e in doc.modelspace() if e.dxf.layer == "SHEET"]) == 1
    rows = list(csv.reader((out / "bom.csv").open(encoding="utf-8")))
    sections = {r[0] for r in rows[1:]}
    assert {"листи", "деталі", "рейки", "заготовки", "компоненти"} <= sections
    parts_rows = {r[1]: int(r[3]) for r in rows if r[0] == "деталі"}
    assert parts_rows["W-R05"] == 2 and parts_rows["W-R00A"] == 1


def test_oversized_part_rejected(laid_out):
    project, _, _, _ = laid_out
    from avia.parts2d import Part2D

    with pytest.raises(ValueError, match="split_for_sheet"):
        nest(project, [Part2D("BIG", "balsa-3", box(0, 0, 900, 40))])
    assert unary_union([box(0, 0, 1, 1)]).area == 1
