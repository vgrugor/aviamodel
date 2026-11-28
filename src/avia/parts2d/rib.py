"""Нервюра як плоска деталь.

Система нервюри: X — уздовж хорди назад (як X моделі), Y — вгору (Z моделі).
До закрутки передня кромка в (0, 0), задня — в (chord, 0). Закрутка повертає
контур навколо задньої кромки (вона лишається прямою на стапелі); додатна
закрутка піднімає передню кромку, від'ємна (washout) опускає.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from ..airfoil import Airfoil
from .font import text_strokes, text_width
from .part import Part2D

MIN_LABEL_HEIGHT = 1.5
"""Нижче цієї висоти напис не читається після гравіювання — тоді попередження."""


def rib_outline(airfoil: Airfoil, chord: float, twist_deg: float = 0.0) -> Polygon:
    pts = airfoil.loop() * chord
    if twist_deg:
        pts = _rotate_about(pts, (chord, 0.0), twist_deg)
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def _rotate_about(pts: np.ndarray, center: tuple[float, float], twist_deg: float) -> np.ndarray:
    # кут -twist у звичному CCW-сенсі: додатна закрутка піднімає ПК, що лежить ліворуч від ЗК
    a = np.radians(-twist_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = np.asarray(center)
    return (pts - c) @ rot.T + c


def make_rib(
    part_id: str,
    material: str,
    airfoil: Airfoil,
    chord: float,
    twist_deg: float = 0.0,
    label_height: float = 3.0,
) -> Part2D:
    outline = rib_outline(airfoil, chord, twist_deg)
    warnings: list[str] = []
    engrave = _label(part_id, airfoil, chord, twist_deg, outline, label_height, warnings)
    return Part2D(part_id, material, outline, engrave, grain_deg=0.0, warnings=tuple(warnings))


def _label(
    text: str,
    airfoil: Airfoil,
    chord: float,
    twist_deg: float,
    outline: Polygon,
    height: float,
    warnings: list[str],
) -> tuple[np.ndarray, ...]:
    """Напис по центру найтовщої частини, зменшений, щоб влізти в контур."""
    _, x_t = airfoil.max_thickness()
    xs = airfoil.x
    i = int(np.argmin(np.abs(xs - x_t)))
    center = np.array([x_t * chord, airfoil.camber()[i] * chord])
    local_t = airfoil.thickness()[i] * chord

    h = min(height, 0.6 * local_t)
    while h >= MIN_LABEL_HEIGHT:
        w = text_width(text, h)
        if w <= 0.45 * chord:
            strokes = [s + center - [w / 2, h / 2] for s in text_strokes(text, h)]
            if twist_deg:
                strokes = [_rotate_about(s, (chord, 0.0), twist_deg) for s in strokes]
            inner = outline.buffer(-0.5)
            if all(_inside(inner, s) for s in strokes):
                return tuple(strokes)
        h *= 0.9
    warnings.append(f"напис '{text}' не вміщується в нервюру — не гравіюється")
    return ()


def _inside(poly: Polygon, pts: np.ndarray) -> bool:
    geom = Point(pts[0]) if len(pts) == 1 else LineString(pts)
    return poly.contains(geom)
