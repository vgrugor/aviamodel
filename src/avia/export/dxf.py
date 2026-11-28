"""DXF для LightBurn: R2000, мм, лише LWPOLYLINE, один файл на лист.

Шари (ADR-0006, спека §9):
- ``CUT_INNER`` — отвори й пази (різати першими, щоб деталь не зсунулась);
- ``CUT_OUTER`` — зовнішні контури;
- ``ENGRAVE`` — номери деталей і мітки (гравіювання лініями);
- ``SHEET`` — рамка листа, не ріжеться.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import ezdxf
from ezdxf import units

from ..parts2d import Part2D

LAYERS: dict[str, int] = {
    # назва → колір ACI (у LightBurn колір = шар)
    "CUT_INNER": 1,  # червоний
    "CUT_OUTER": 5,  # синій
    "ENGRAVE": 3,  # зелений
    "SHEET": 8,  # сірий
}


@dataclass(frozen=True)
class SheetLayout:
    """Лист із уже розміщеними деталями (координати листа, мм)."""

    width: float
    height: float
    parts: tuple[Part2D, ...]
    kerf: float


def write_sheet_dxf(layout: SheetLayout, path: Path) -> Path:
    doc = ezdxf.new("R2000", setup=False)
    doc.units = units.MM
    doc.header["$MEASUREMENT"] = 1
    for name, color in LAYERS.items():
        doc.layers.add(name, color=color)
    msp = doc.modelspace()

    frame = [(0, 0), (layout.width, 0), (layout.width, layout.height), (0, layout.height)]
    msp.add_lwpolyline(frame, close=True, dxfattribs={"layer": "SHEET"})

    # спершу всі внутрішні контури, потім зовнішні: порядок у файлі = порядок за замовчуванням
    cut = [p.cut_outline(layout.kerf) for p in layout.parts]
    for poly in cut:
        for ring in poly.interiors:
            msp.add_lwpolyline(_open(ring.coords), close=True, dxfattribs={"layer": "CUT_INNER"})
    for poly in cut:
        msp.add_lwpolyline(
            _open(poly.exterior.coords), close=True, dxfattribs={"layer": "CUT_OUTER"}
        )
    for part in layout.parts:
        for stroke in part.engrave:
            msp.add_lwpolyline([tuple(p) for p in stroke], dxfattribs={"layer": "ENGRAVE"})

    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(path)
    return path


def _open(coords) -> list[tuple[float, float]]:
    """Shapely дублює першу точку в кінці; LWPOLYLINE з close=True цього не потребує."""
    pts = [(float(x), float(y)) for x, y in coords]
    return pts[:-1] if len(pts) > 1 and pts[0] == pts[-1] else pts
