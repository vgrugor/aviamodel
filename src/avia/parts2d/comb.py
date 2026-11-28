"""Калібрувальна гребінка (FitComb) і шип-зразок.

Гребінка: смуга з відкритими пазами шириною ``виміряна товщина + c`` для
``c`` від −delta до +delta з кроком step. Під кожним пазом гравіюється ``c``.
Вставте в пази шматок того самого листа: значення ``c`` паза, де посадка
найкраща, — це ``fit_clearance`` для calibration.yaml.

Шип-зразок: прямокутник із номінальною шириною ``TAB_WIDTH``. Його фактична
ширина, виміряна штангенциркулем, показує похибку kerf: якщо зразок вужчий за
номінал на e, kerf треба збільшити на e (і навпаки).
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from ..config.models import SheetMaterial
from .font import GLYPHS, text_strokes, text_width
from .part import Part2D

SLOT_DEPTH = 8.0
LABEL_HEIGHT = 2.5
TAB_WIDTH = 10.0
TAB_LENGTH = 40.0
_GAP = 2.0


def clearances(delta: float, step: float) -> list[float]:
    n = int(round(delta / step))
    return [round(i * step, 4) for i in range(-n, n + 1)]


def format_clearance(c: float) -> str:
    """+0.05 → '+.05', 0 → '0', -0.1 → '-.10'."""
    if abs(c) < 1e-9:
        return "0"
    return f"{c:+.2f}".replace("0.", ".", 1)


def engrave_safe(text: str) -> str:
    return "".join(ch if ch.upper() in GLYPHS else "_" for ch in text)


def make_comb(material: SheetMaterial, delta: float, step: float, min_web: float) -> Part2D:
    t = material.thickness.measured
    cs = clearances(delta, step)
    widths = [t + c for c in cs]
    if min(widths) <= 0:
        raise ValueError(f"{material.id}: delta {delta} більша за товщину {t}")

    label_w = max(text_width(format_clearance(c), LABEL_HEIGHT) for c in cs)
    pitch = max(max(widths) + 2 * min_web, label_w + _GAP)
    header = engrave_safe(f"{material.id} K{material.laser.kerf:g}")
    length = max(pitch * len(cs) + 2 * min_web, text_width(header, LABEL_HEIGHT) + 2 * _GAP)
    body = SLOT_DEPTH + _GAP + LABEL_HEIGHT + _GAP + LABEL_HEIGHT + _GAP  # пази, підписи, шапка
    height = body

    # контур проти годинникової стрілки, пази відкриті вгору
    x0 = (length - pitch * len(cs)) / 2
    pts: list[tuple[float, float]] = [(0, 0), (length, 0), (length, height)]
    for i in reversed(range(len(cs))):
        cx = x0 + (i + 0.5) * pitch
        w = widths[i]
        pts += [
            (cx + w / 2, height),
            (cx + w / 2, height - SLOT_DEPTH),
            (cx - w / 2, height - SLOT_DEPTH),
            (cx - w / 2, height),
        ]
    pts.append((0, height))
    outline = Polygon(pts)

    engrave: list[np.ndarray] = []
    y_label = height - SLOT_DEPTH - _GAP - LABEL_HEIGHT
    for i, c in enumerate(cs):
        text = format_clearance(c)
        cx = x0 + (i + 0.5) * pitch
        engrave += [
            s + [cx - text_width(text, LABEL_HEIGHT) / 2, y_label]
            for s in text_strokes(text, LABEL_HEIGHT)
        ]
    engrave += [s + [_GAP, _GAP] for s in text_strokes(header, LABEL_HEIGHT)]
    return Part2D(f"COMB-{material.id}", material.id, outline, tuple(engrave), grain_deg=0.0)


def make_tab_sample(material: SheetMaterial) -> Part2D:
    outline = Polygon([(0, 0), (TAB_LENGTH, 0), (TAB_LENGTH, TAB_WIDTH), (0, TAB_WIDTH)])
    text = f"{TAB_WIDTH:.2f}"
    h = LABEL_HEIGHT
    engrave = tuple(
        s + [(TAB_LENGTH - text_width(text, h)) / 2, (TAB_WIDTH - h) / 2]
        for s in text_strokes(text, h)
    )
    return Part2D(f"TAB-{material.id}", material.id, outline, engrave, grain_deg=0.0)
