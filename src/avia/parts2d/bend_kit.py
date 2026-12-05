"""Пробний набір згину обшивки (skin-unfold): нервюра + смужка обшивки з лінійками.

Перевірка розгортки до різання всієї обшивки: смужка — шматок розгортки першої панелі
шириною ``STRIP_WIDTH`` уздовж першої проміжної нервюри з виступами (її пази, лінія згину,
лінії скосу — як у справжній обшивці, з поточним ``foam.skin_neutral_depth``). Нижній паз
ставиться на нижній виступ нервюри, смужка загинається по носку; верхній паз має сісти на
верхній виступ, а кінці біля ЗК — зійтися.

Лінійки: біля обох кінців смужки поперечні риски через 1 мм (довші — через 5) на всю ширину
— їх видно й з торця, коли кінці лягають один на одного. Риска верхньої лінійки, на якій
закінчується нижній кінець, — на скільки верх виходить за низ (Δ > 0); риска нижньої
лінійки, на якій закінчується верхній, — на скільки верх не доходить (Δ < 0). Δ — у
``calibration.yaml → bend_tests``: програма уточнить ``skin_neutral_depth``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Polygon, box

from ..config import Project
from ..geometry import RibStation, StationKind, WingGeometry
from .comb import engrave_safe
from .font import text_strokes, text_width
from .part import Part2D

STRIP_WIDTH = 26.0
"""Ширина смужки вздовж розмаху, мм."""
RULER = 20
"""Довжина лінійки від кінця смужки, мм."""
MARK_H = 2.5


@dataclass(frozen=True)
class BendKit:
    rib: Part2D
    strip: Part2D
    station: RibStation
    depth: float
    """``foam.skin_neutral_depth``, з яким вирізано смужку."""
    per_mm: float
    """На скільки змінити глибину на 1 мм Δ: 1 / (товщина × кут від нижнього виступу до ЗК
    верху)."""


def test_station(project: Project, wing: WingGeometry) -> RibStation | None:
    """Перша проміжна нервюра першої панелі з виступами (поза кишенею під ключ)."""
    from .foam_ribs import tab_ranges
    from .spar_web import in_pocket
    from .wrap_skin import panel_stations

    for st in panel_stations(wing, 0)[1:-1]:
        if (
            st.kind is StationKind.fill
            and not in_pocket(project, wing, st)
            and len(tab_ranges(project, wing, st)) == 1
        ):
            return st
    return None


def per_mm(project: Project, wing: WingGeometry, st: RibStation) -> float:
    from .foam_ribs import tab_ranges
    from .wrap_skin import bend_turn

    (r,) = tab_ranges(project, wing, st)
    t = project.materials[project.spec.wing.materials.skin].thickness.measured
    return 1.0 / (t * bend_turn(st, 0.5 * (r[0] + r[1])))


def _ruler(end: np.ndarray, inward: np.ndarray, across: np.ndarray, half: float) -> list:
    """Риски від кінця смужки ``end`` (точка на осі смужки) усередину."""
    out = []
    for mm in range(1, RULER + 1):
        p = end + inward * mm
        h = half if mm % 5 == 0 else 0.45 * half
        out.append(np.vstack([p - across * h, p + across * h]))
    return out


def make_bend_kit(project: Project, wing: WingGeometry) -> BendKit | None:
    from .foam_ribs import build_foam_rib_parts
    from .wrap_skin import build_wrap_skin_parts

    st = test_station(project, wing)
    if st is None:
        return None
    rib = next(r for r in build_foam_rib_parts(project, wing) if r.id == st.id)
    skin = next(q for q in build_wrap_skin_parts(project, wing) if q.id == "W1-SKIN-R")
    # пази нервюр у розгортці — витягнуті вздовж контуру (Y); групи за X — по нервюрі, у
    # порядку проміжних станцій з виступами
    from .foam_ribs import tab_ranges
    from .wrap_skin import panel_stations

    holes = [Polygon(h) for h in skin.outline.interiors]
    rib_holes = sorted(
        (h for h in holes if h.bounds[3] - h.bounds[1] > h.bounds[2] - h.bounds[0]),
        key=lambda h: h.centroid.x,
    )
    groups: list[list[Polygon]] = []
    for h in rib_holes:
        if groups and abs(h.centroid.x - groups[-1][0].centroid.x) < 8.0:
            groups[-1].append(h)
        else:
            groups.append([h])
    tabbed = [s.id for s in panel_stations(wing, 0)[1:-1] if tab_ranges(project, wing, s)]
    mine = groups[tabbed.index(st.id)]
    xc = float(np.mean([h.centroid.x for h in mine]))
    _, miny, _, maxy = skin.outline.bounds
    band = box(xc - STRIP_WIDTH / 2, miny - 1, xc + STRIP_WIDTH / 2, maxy + 1)
    strip = skin.outline.intersection(band)
    if not isinstance(strip, Polygon):
        strip = max(strip.geoms, key=lambda g: g.area)
    lines = []
    for ln in skin.engrave[:3]:  # згин і скоси; написи обшивки на смужці — уривками
        cut = LineString(ln).intersection(band)
        for g in getattr(cut, "geoms", [cut]):
            if g.geom_type == "LineString" and g.length > 0.5:
                lines.append(np.asarray(g.coords))
    # кінці смужки — по її осі (край ЗК у розгортці трохи скошений)
    col = strip.intersection(LineString([(xc, miny - 10), (xc, maxy + 10)]))
    _, sy0, _, sy1 = col.bounds
    half = STRIP_WIDTH / 2 - 1.0
    across = np.array([1.0, 0.0])
    lines += _ruler(np.array([xc, sy0]), np.array([0.0, 1.0]), across, half)
    lines += _ruler(np.array([xc, sy1]), np.array([0.0, -1.0]), across, half)
    depth = project.settings.foam.skin_neutral_depth
    text = engrave_safe(f"{st.id} D{depth:.2f}")
    tw = text_width(text, MARK_H)
    # підпис уздовж смужки між нижнім пазом і лінією згину (поворот на 90° проти год.)
    lo_slot = min(h.bounds[3] for h in mine)
    fold_y = 0.5 * (sy0 + sy1)
    y0 = 0.5 * (lo_slot + fold_y) - tw / 2
    lines += [
        np.column_stack([xc + MARK_H / 2 - g[:, 1], y0 + g[:, 0]])
        for g in text_strokes(text, MARK_H)
    ]
    sid = f"BEND-{st.id}"
    strip_part = Part2D(sid, skin.material, strip, tuple(lines), skin.grain_deg, (), 1)
    rib_part = Part2D(rib.id, rib.material, rib.outline, rib.engrave, rib.grain_deg, (), 1)
    return BendKit(rib_part, strip_part, st, depth, per_mm(project, wing, st))
