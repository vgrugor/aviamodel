"""Розрізання деталей, більших за робочу зону листа, на частини зі стиками (ADR-0006).

Деталь спершу повертається під волокна листа (як при розкладці). Якщо вона довша
за робочу зону — ріжеться поперечними лініями (x = const у системі листа), якщо
ширша — поздовжніми (y = const, склеювання смуг уздовж волокон). Частини повертаються
назад у систему деталі, тож їхнє положення в моделі не змінюється.

Стики:
- фанера, поперечний розріз — «пазл»: шипи з круглою головкою, що замикають стик;
- бальза й поздовжні розрізи — встик; на обох частинах гравіюється мітка стику
  (``J1``, ``J2``…), щоб склеїти правильні краї.

Деталь може підказати, де її краще різати (``Part2D.cut_zones``): наприклад, борт
фюзеляжу — під дублером, щоб стик був перекритий.
"""

from __future__ import annotations

import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..config.models import LaserBed, MaterialKind, SheetMaterial
from ..parts2d import Part2D
from ..parts2d.font import text_strokes, text_width
from . import grain_rotation, usable_sheet

PUZZLE_HEAD = 8.0
"""Діаметр головки шипа «пазл», мм."""
PUZZLE_PITCH = 30.0
MARK_HEIGHT = 2.5


def _polys(g: BaseGeometry) -> list[Polygon]:
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon) and x.area > 1.0]


def _puzzle_tabs(outline: Polygon, x: float, min_web: float) -> BaseGeometry | None:
    """Шипи на лінії x = const, що виступають у бік +x."""
    line = outline.intersection(LineString([(x, -1e5), (x, 1e5)]))
    segs = [g for g in getattr(line, "geoms", [line]) if isinstance(g, LineString) and g.length > 0]
    tabs = []
    r = PUZZLE_HEAD / 2
    for seg in segs:
        y0, y1 = seg.bounds[1], seg.bounds[3]
        n = max(1, int((y1 - y0) // PUZZLE_PITCH))
        for k in range(n):
            yc = y0 + (k + 0.5) * (y1 - y0) / n
            head = Point(x + r + 0.5, yc).buffer(r, quad_segs=16)
            neck = box(x - 0.01, yc - 0.3 * PUZZLE_HEAD, x + r + 0.5, yc + 0.3 * PUZZLE_HEAD)
            tab = unary_union([head, neck])
            if outline.buffer(-min_web).contains(
                tab.difference(box(-1e5, -1e5, x, 1e5)).buffer(0.01)
            ):
                tabs.append(tab)
    return unary_union(tabs) if tabs else None


def _mark(text: str, piece: Polygon, x: float, y: float, side: float) -> list[np.ndarray]:
    w = text_width(text, MARK_HEIGHT)
    ox = x + (2.0 if side > 0 else -2.0 - w)
    strokes = [s + [ox, y - MARK_HEIGHT / 2] for s in text_strokes(text, MARK_HEIGHT)]
    inner = piece.buffer(-0.5)
    return strokes if all(inner.contains(LineString(s)) for s in strokes) else []


def _zones_after_rotation(
    zones: tuple[tuple[float, float], ...], rot: float
) -> list[tuple[float, float]]:
    """Зони розрізу (проміжки X деталі) після повороту під волокна: при 0° — як є, при 180° —
    дзеркально; при іншому куті поперечний розріз уже не X = const, тож зони не діють."""
    r = rot % 360
    if math.isclose(r, 0, abs_tol=1e-6) or math.isclose(r, 360, abs_tol=1e-6):
        return list(zones)
    if math.isclose(r, 180, abs_tol=1e-6):
        return [(-b, -a) for a, b in zones]
    return []


def _cut_positions(
    minx: float, maxx: float, n: int, w: float, zones: list[tuple[float, float]]
) -> list[float]:
    """n − 1 поперечних розрізів, кожна частина ≤ w. Без зон — рівні частини; із зонами
    кожен розріз — найближча до рівного поділу точка зони, де решта ще вміщується."""
    cuts: list[float] = []
    prev = minx
    for k in range(1, n):
        lo, hi = max(prev, maxx - (n - k) * w), prev + w
        target = min(max(minx + k * (maxx - minx) / n, lo), hi)
        best = None
        for a, b in zones:
            a2, b2 = max(a, lo), min(b, hi)
            if a2 <= b2:
                c = min(max(target, a2), b2)
                if best is None or abs(c - target) < abs(best - target):
                    best = c
        prev = target if best is None else best
        cuts.append(prev)
    return cuts


def split_for_sheet(
    part: Part2D,
    material: SheetMaterial,
    bed: LaserBed,
    margin: float,
    min_web: float,
    spacing: float = 0.0,
) -> list[Part2D]:
    """``spacing`` — відступ між деталями, який додає розкладка (``nesting.part_spacing``):
    частина має вміститися в зону разом із ним."""
    W, H = usable_sheet(material, bed)
    allowance = 2 * margin + material.laser.kerf + spacing
    W, H = W - allowance, H - allowance
    rot = grain_rotation(part, material)
    rp = part.transformed(rotate_deg=rot)
    minx, miny, maxx, maxy = rp.outline.bounds
    L, Wd = maxx - minx, maxy - miny
    if L <= W and Wd <= H:
        return [part]
    puzzle = material.kind is MaterialKind.plywood
    allow = PUZZLE_HEAD + 1.0 if puzzle else 0.0
    nx = max(1, math.ceil(L / (W - allow)))
    ny = max(1, math.ceil(Wd / H))
    xs = _cut_positions(minx, maxx, nx, W - allow, _zones_after_rotation(part.cut_zones, rot))
    ys = [miny + k * Wd / ny for k in range(1, ny)]

    outline = rp.outline
    tabs = tabs_fit = None
    if puzzle and xs:
        tabs = unary_union([t for x in xs if (t := _puzzle_tabs(outline, x, min_web)) is not None])
        if tabs.is_empty:
            tabs = None
        else:
            # гніздо — номінальне, шип менший на посадку (як паз під шип)
            cl = max(material.laser.fit_clearance, 0.0)
            tabs_fit = tabs.buffer(-cl / 2) if cl > 0 else tabs

    cells = []
    xb = [minx - 1, *xs, maxx + 1]
    yb = [miny - 1, *ys, maxy + 1]
    for j in range(len(yb) - 1):
        for i in range(len(xb) - 1):
            cell = box(xb[i], yb[j], xb[i + 1], yb[j + 1])
            if tabs is not None:
                if i > 0:
                    cell = cell.difference(tabs.intersection(box(xb[i] - 1, -1e5, xb[i + 1], 1e5)))
                if i < len(xb) - 2:
                    zone = box(xb[i + 1] - 1, -1e5, xb[i + 1] + 2 * PUZZLE_HEAD, 1e5)
                    cell = unary_union([cell, tabs_fit.intersection(zone)])
            cells.append(cell)

    pieces = []
    for cell in cells:
        for poly in _polys(outline.intersection(cell)):
            engrave = [s for s in rp.engrave if poly.contains(LineString(s))]
            for k, x in enumerate(xs):
                if (
                    abs(poly.bounds[0] - x) < 1.0 + PUZZLE_HEAD
                    or abs(poly.bounds[2] - x) < 1.0 + PUZZLE_HEAD
                ):
                    y = 0.5 * (poly.bounds[1] + poly.bounds[3])
                    side = 1.0 if poly.centroid.x > x else -1.0
                    engrave += _mark(
                        f"J{k + 1}", poly, x + side * (PUZZLE_HEAD + 1 if puzzle else 0), y, side
                    )
            for k, y in enumerate(ys):
                if abs(poly.bounds[1] - y) < 1.0 or abs(poly.bounds[3] - y) < 1.0:
                    xm = 0.5 * (poly.bounds[0] + poly.bounds[2])
                    side = 1.0 if poly.centroid.y > y else -1.0
                    strokes = [
                        s + [xm - 4, y + (1.5 if side > 0 else -1.5 - MARK_HEIGHT)]
                        for s in text_strokes(f"S{k + 1}", MARK_HEIGHT)
                    ]
                    if all(poly.buffer(-0.5).contains(LineString(s)) for s in strokes):
                        engrave += strokes
            pieces.append((poly, engrave))

    out = []
    pieces.sort(key=lambda pe: (round(pe[0].bounds[1]), pe[0].bounds[0]))
    for n, (poly, engrave) in enumerate(pieces, start=1):
        back = affinity.rotate(poly, -rot, origin=(0, 0))
        c, s = math.cos(math.radians(-rot)), math.sin(math.radians(-rot))
        R = np.array([[c, -s], [s, c]])
        eng = tuple(st @ R.T for st in engrave)
        grain = part.grain_deg
        out.append(
            Part2D(
                f"{part.id}.{n}",
                part.material,
                back,
                eng,
                grain,
                part.warnings,
                part.quantity,
                part.mirrored_pair,
            )
        )
    return out
