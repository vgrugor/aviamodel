from pathlib import Path

import ezdxf
import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.export.dxf import LAYERS, SheetLayout, write_sheet_dxf
from avia.parts2d import Part2D, make_rib, rib_outline, text_strokes, text_width
from avia.parts2d.font import GLYPHS

LIB = AirfoilLibrary()
AG35 = LIB.get("ag35")


def test_rib_chord_without_twist():
    poly = rib_outline(AG35, 180.0)
    minx, _, maxx, _ = poly.bounds
    assert minx == pytest.approx(0.0, abs=0.01)
    assert maxx == pytest.approx(180.0, abs=0.01)


def test_twist_rotates_about_trailing_edge():
    chord, twist = 180.0, -2.0
    flat = rib_outline(AG35, chord)
    twisted = rib_outline(AG35, chord, twist)
    # ЗК на місці
    te = np.array([chord, 0.0])
    assert min(np.linalg.norm(np.asarray(twisted.exterior.coords) - te, axis=1)) < 0.3
    # washout опускає ПК на chord·sin(|twist|)
    le_twisted = np.asarray(twisted.exterior.coords)[
        np.argmin(np.asarray(twisted.exterior.coords)[:, 0])
    ]
    assert le_twisted[1] == pytest.approx(-chord * np.sin(np.radians(2.0)), abs=0.3)
    assert twisted.area == pytest.approx(flat.area, rel=1e-6)


def test_kerf_grows_outline_by_half_kerf():
    rib = make_rib("R1", "balsa-2", AG35, 180.0)
    kerf = 0.2
    cut = rib.cut_outline(kerf)
    # кожна точка нового контуру на відстані kerf/2 від номінального
    d = [rib.outline.exterior.distance(LineString([p, p])) for p in cut.exterior.coords]
    assert np.allclose(d, kerf / 2, atol=1e-3)
    assert cut.area == pytest.approx(rib.outline.area + rib.outline.length * kerf / 2, rel=0.01)


def test_kerf_shrinks_holes():
    outer = [(0, 0), (50, 0), (50, 30), (0, 30)]
    hole = [(10, 10), (20, 10), (20, 13), (10, 13)]  # паз 10×3
    part = Part2D("P", "m", Polygon(outer, [hole]))
    cut = part.cut_outline(0.2)
    (ring,) = cut.interiors
    minx, miny, maxx, maxy = Polygon(ring).bounds
    assert maxy - miny == pytest.approx(3.0 - 0.2, abs=1e-6)
    assert maxx - minx == pytest.approx(10.0 - 0.2, abs=1e-6)


def test_zero_kerf_is_identity():
    rib = make_rib("R1", "balsa-2", AG35, 180.0)
    assert rib.cut_outline(0.0).equals(rib.outline)


def test_label_inside_rib():
    rib = make_rib("W1-R01", "balsa-2", AG35, 180.0, twist_deg=-2.0, label_height=3.0)
    assert rib.engrave and not rib.warnings
    for s in rib.engrave:
        assert rib.outline.contains(LineString(s))


def test_label_dropped_with_warning_when_too_thin():
    rib = make_rib("W1-R99-LONG-LABEL", "balsa-2", AG35, 25.0)
    assert rib.engrave == ()
    assert rib.warnings


def test_font_covers_id_charset():
    for ch in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-+./_ ":
        assert ch in GLYPHS
    strokes = text_strokes("w1-r0", 6.0)  # закінчується гліфом на всю ширину
    xs = np.concatenate([s[:, 0] for s in strokes])
    assert xs.max() == pytest.approx(text_width("W1-R0", 6.0))
    with pytest.raises(ValueError):
        text_strokes("Ж", 3.0)


def test_grain_follows_rotation():
    rib = make_rib("R1", "m", AG35, 100.0)
    assert rib.transformed(rotate_deg=90).grain_deg == 90
    assert rib.transformed(rotate_deg=180).grain_deg == 0


def test_dxf_structure(tmp_path: Path):
    rib = make_rib("R1", "balsa-2", AG35, 180.0)
    hole_part = Part2D(
        "P",
        "balsa-2",
        Polygon(
            [(300, 40), (350, 40), (350, 70), (300, 70)],
            [[(310, 50), (320, 50), (320, 53), (310, 53)]],
        ),
    )
    placed = rib.transformed(dx=5, dy=5)
    path = write_sheet_dxf(SheetLayout(600, 100, (placed, hole_part), 0.12), tmp_path / "s.dxf")

    doc = ezdxf.readfile(path)
    assert doc.dxfversion == "AC1015"  # R2000
    assert doc.units == ezdxf.units.MM
    for name, color in LAYERS.items():
        assert doc.layers.get(name).color == color
    entities = list(doc.modelspace())
    assert {e.dxftype() for e in entities} == {"LWPOLYLINE"}
    by_layer = {}
    for e in entities:
        by_layer.setdefault(e.dxf.layer, []).append(e)
    assert len(by_layer["SHEET"]) == 1
    assert len(by_layer["CUT_OUTER"]) == 2
    assert len(by_layer["CUT_INNER"]) == 1
    assert by_layer["ENGRAVE"]
    assert all(e.closed for e in by_layer["CUT_OUTER"] + by_layer["CUT_INNER"])
    # внутрішні контури йдуть у файлі раніше за зовнішні
    layers_in_order = [e.dxf.layer for e in entities if e.dxf.layer.startswith("CUT")]
    assert layers_in_order.index("CUT_OUTER") > layers_in_order.index("CUT_INNER")
    # усе в межах листа
    for e in entities:
        for x, y, *_ in e.get_points():
            assert 0 <= x <= 600 and 0 <= y <= 100


def test_cli_rib(example_dir: Path):
    out = example_dir / "out" / "r.dxf"
    assert main(["rib", str(example_dir / "project.yaml"), "--twist", "-2", "--out", str(out)]) == 0
    doc = ezdxf.readfile(out)
    outer = [e for e in doc.modelspace() if e.dxf.layer == "CUT_OUTER"]
    xs = [p[0] for p in outer[0].get_points()]
    # хорда 180 мм уздовж волокон (X листа), плюс kerf
    assert max(xs) - min(xs) == pytest.approx(180 * np.cos(np.radians(2)) + 0.12, abs=0.5)


def test_cli_rib_too_big_for_sheet(example_dir: Path, capsys):
    assert main(["rib", str(example_dir / "project.yaml"), "--chord", "700"]) == 1
    assert "не вміщується" in capsys.readouterr().err
