from pathlib import Path

import ezdxf
import pytest
from shapely.geometry import LineString, Polygon

from avia.cli import main
from avia.config import load_project
from avia.parts2d import make_comb, make_tab_sample
from avia.parts2d.comb import SLOT_DEPTH, TAB_WIDTH, clearances, format_clearance


@pytest.fixture
def project(example_dir: Path):
    return load_project(example_dir / "project.yaml")


def slot_widths(poly: Polygon) -> list[float]:
    """Ширини відкритих пазів, зміряні горизонтальним перерізом на половині глибини."""
    _, _, _, top = poly.bounds
    minx, _, maxx, _ = poly.bounds
    y = top - SLOT_DEPTH / 2
    gaps = LineString([(minx - 1, y), (maxx + 1, y)]).difference(poly)
    inner = [g for g in getattr(gaps, "geoms", [gaps]) if minx < g.bounds[0] and g.bounds[2] < maxx]
    return sorted((g.length for g in inner), key=lambda w: w)


def test_clearance_series():
    assert clearances(0.2, 0.05) == [-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2]


@pytest.mark.parametrize(("c", "text"), [(0.0, "0"), (0.05, "+.05"), (-0.1, "-.10"), (0.2, "+.20")])
def test_format_clearance(c, text):
    assert format_clearance(c) == text


def test_nominal_slot_widths_are_thickness_plus_clearance(project):
    m = project.materials["balsa-2"]
    comb = make_comb(m, 0.2, 0.05, 3.0)
    expected = [m.thickness.measured + c for c in clearances(0.2, 0.05)]
    assert slot_widths(comb.outline) == pytest.approx(sorted(expected), abs=1e-9)


def test_kerf_compensated_slots_are_narrower_by_kerf(project):
    m = project.materials["balsa-2"]
    comb = make_comb(m, 0.2, 0.05, 3.0)
    cut = comb.cut_outline(m.laser.kerf)
    nominal = slot_widths(comb.outline)
    assert slot_widths(cut) == pytest.approx([w - m.laser.kerf for w in nominal], abs=1e-6)


def test_webs_not_thinner_than_min(project):
    m = project.materials["ply-3"]
    min_web = 3.0
    comb = make_comb(m, 0.2, 0.05, min_web)
    _, _, _, top = comb.outline.bounds
    y = top - SLOT_DEPTH / 2
    minx, _, maxx, _ = comb.outline.bounds
    teeth = LineString([(minx, y), (maxx, y)]).intersection(comb.outline)
    widths = [g.length for g in getattr(teeth, "geoms", [teeth])]
    assert min(widths) >= min_web - 1e-9


def test_labels_inside_comb(project):
    comb = make_comb(project.materials["balsa-1.5"], 0.2, 0.05, 3.0)
    assert len(comb.engrave) > 0
    for s in comb.engrave:
        assert comb.outline.contains(LineString(s))


def test_too_large_delta_rejected(project):
    with pytest.raises(ValueError, match="більша за товщину"):
        make_comb(project.materials["balsa-1.5"], 2.0, 0.5, 3.0)


def test_tab_sample_nominal_width(project):
    tab = make_tab_sample(project.materials["balsa-2"])
    _, miny, _, maxy = tab.outline.bounds
    assert maxy - miny == TAB_WIDTH


def test_cli_comb_writes_one_dxf_per_sheet_material(example_dir: Path):
    out = example_dir / "combs"
    assert main(["comb", str(example_dir / "project.yaml"), "--out", str(out)]) == 0
    files = sorted(p.name for p in out.glob("*.dxf"))
    assert files == [
        "comb-balsa-1.5.dxf",
        "comb-balsa-2.dxf",
        "comb-balsa-3.dxf",
        "comb-ply-1.5.dxf",
        "comb-ply-3.dxf",
    ]
    doc = ezdxf.readfile(out / "comb-balsa-2.dxf")
    outer = [e for e in doc.modelspace() if e.dxf.layer == "CUT_OUTER"]
    assert len(outer) == 2  # гребінка + шип-зразок


def test_cli_comb_material_filter(example_dir: Path, capsys):
    out = example_dir / "combs"
    args = ["comb", str(example_dir / "project.yaml"), "--out", str(out)]
    assert main([*args, "--material", "ply-3"]) == 0
    assert [p.name for p in out.glob("*.dxf")] == ["comb-ply-3.dxf"]
    assert main([*args, "--material", "pine-5x3"]) == 1
    assert "немає листових матеріалів" in capsys.readouterr().err
