"""Розміщення гравійованого напису всередині деталі."""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry

from .font import text_strokes, text_width

MIN_LABEL_HEIGHT = 1.5
_BIG = 1e5


def fit_label(
    text: str, piece: Polygon, height: float, prefer: str = "back"
) -> tuple[np.ndarray, ...]:
    """Найбільший напис (≤ height), що вміщується в деталь; порожньо, якщо ніде.

    ``prefer`` — звідки починати пошук уздовж X: "back" (з кінця), "front", "center".
    """
    inner = piece.buffer(-0.8)
    if inner.is_empty:
        return ()
    minx, _, maxx, _ = inner.bounds
    span = maxx - minx
    us = np.linspace(maxx - 0.15 * span, minx + 0.15 * span, 25)
    if prefer == "front":
        us = us[::-1]
    elif prefer == "center":
        mid = 0.5 * (minx + maxx)
        us = np.array(sorted(us, key=lambda u: abs(u - mid)))
    h = height
    while h >= MIN_LABEL_HEIGHT:
        w = text_width(text, h)
        for u in us:
            col = inner.intersection(LineString([(u, -_BIG), (u, _BIG)]))
            # колонка може складатися з кількох відрізків (отвори, пази)
            for seg in sorted(getattr(col, "geoms", [col]), key=lambda g: -g.length):
                if seg.is_empty or seg.length < h + 0.5:
                    continue
                lo, hi = seg.bounds[1], seg.bounds[3]
                origin = np.array([u - w / 2, 0.5 * (lo + hi) - h / 2])
                strokes = [s + origin for s in text_strokes(text, h)]
                if all(inner.contains(LineString(s)) for s in strokes):
                    return tuple(strokes)
        h *= 0.9
    return ()


def end_marks(
    piece: Polygon,
    root_left: bool,
    height: float,
    zone: float,
    avoid: BaseGeometry | None = None,
) -> list[list[np.ndarray]]:
    """Мітки кінців деталі, що йде вздовж розмаху (X): «IN» — біля кінця до кореня, «OUT» —
    біля дальнього, кожна в межах ``zone`` мм від свого кінця, оминаючи ``avoid``.
    Повертає знайдені (IN першою); не вміщується — менше двох."""
    minx, _, maxx, _ = piece.bounds
    left = box(minx, -_BIG, minx + zone, _BIG)
    right = box(maxx - zone, -_BIG, maxx, _BIG)
    out = []
    for text, z in (("IN", left if root_left else right), ("OUT", right if root_left else left)):
        area = piece.intersection(z)
        if avoid is not None:
            area = area.difference(avoid.buffer(1.0))
        geoms = [g for g in getattr(area, "geoms", [area]) if g.geom_type == "Polygon"]
        for g in sorted(geoms, key=lambda g: -g.area):
            strokes = list(fit_label(text, g, height, prefer="center"))
            if strokes:
                out.append(strokes)
                break
    return out
