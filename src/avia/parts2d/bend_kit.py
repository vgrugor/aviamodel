"""Пробний набір згину обшивки (skin-unfold): дві нервюри, шматок стінки лонжерона й смужка
обшивки з лінійками.

Перевірка розгортки до різання всієї обшивки: смужка — шматок розгортки першої панелі між
двома сусідніми проміжними нервюрами з виступами (з запасом ``STRIP_MARGIN`` за кожною), з
їхніми пазами, пазами під виступи стінки між ними, лінією згину й лініями скосу — як у
справжній обшивці, з поточним ``foam.skin_neutral_depth``. Широка смужка гнеться, як лист
обшивки (пластина), а не як вузька балка — вузька смужка з тим самим скотчем показала
інакше, ніж повна обшивка. Шматок стінки — той самий відрізок стінки W1-WEB-R з прорізами
«у замок» під обидві нервюри й виступами.

Збирання — як у крилі: стінку — у нижні пази смужки, нервюри — у прорізи стінки й нижні
пази смужки, загнути по носку (скотч — як на обшивці). Верхні пази мають сісти на верхні
виступи, а кінці біля ЗК — зійтися.

Лінійки: біля обох кінців смужки поперечні риски через 1 мм (довші — через 5) на всю ширину
— їх видно й з торця, коли кінці лягають один на одного. Риска верхньої лінійки, на якій
закінчується нижній кінець, — на скільки верх виходить за низ (Δ > 0); риска нижньої
лінійки, на якій закінчується верхній, — на скільки верх не доходить (Δ < 0). Δ — у
``calibration.yaml → bend_tests``: програма уточнить ``skin_neutral_depth``. Якщо сусідньої
нервюри з виступами немає — набір з однією нервюрою.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from ..config import Project
from ..geometry import RibStation, StationKind, WingGeometry
from .comb import engrave_safe
from .font import text_strokes, text_width
from .label import fit_label
from .part import Part2D

STRIP_MARGIN = 12.0
"""Смужка й шматок стінки виходять за крайні нервюри на стільки вздовж розмаху, мм."""
RULER = 20
"""Довжина лінійки від кінця смужки, мм."""
MARK_H = 2.5


@dataclass(frozen=True)
class BendKit:
    ribs: tuple[Part2D, ...]
    """Нервюри набору (дві сусідні; одна — якщо сусідньої з виступами немає)."""
    web: Part2D | None
    """Шматок стінки лонжерона між нервюрами (None — стінки немає)."""
    strip: Part2D
    stations: tuple[RibStation, ...]
    depth: float
    """``foam.skin_neutral_depth``, з яким вирізано смужку."""
    per_mm: float
    """На скільки змінити глибину на 1 мм Δ: 1 / (товщина × кут від нижнього виступу до ЗК
    верху)."""

    @property
    def station(self) -> RibStation:
        return self.stations[0]

    @property
    def frame(self) -> tuple[Part2D, ...]:
        """Нервюри й стінка — усе, що ріжеться не з обшивки."""
        return (*self.ribs, *((self.web,) if self.web else ()))


def _usable(project: Project, wing: WingGeometry, st: RibStation) -> bool:
    from .foam_ribs import tab_ranges
    from .spar_web import in_pocket

    return (
        st.kind is StationKind.fill
        and not in_pocket(project, wing, st)
        and len(tab_ranges(project, wing, st)) == 1
    )


def test_station(project: Project, wing: WingGeometry) -> RibStation | None:
    """Перша проміжна нервюра першої панелі з виступами (поза кишенею під ключ)."""
    from .wrap_skin import panel_stations

    return next((st for st in panel_stations(wing, 0)[1:-1] if _usable(project, wing, st)), None)


def test_stations(project: Project, wing: WingGeometry) -> tuple[RibStation, ...]:
    """``test_station`` і наступна за нею нервюра, якщо вона теж придатна."""
    from .wrap_skin import panel_stations

    st = test_station(project, wing)
    if st is None:
        return ()
    sts = panel_stations(wing, 0)
    k = sts.index(st)
    nxt = sts[k + 1] if k + 1 < len(sts) - 1 else None
    return (st, nxt) if nxt is not None and _usable(project, wing, nxt) else (st,)


def per_mm(project: Project, wing: WingGeometry, st: RibStation) -> float:
    from .foam_ribs import tab_ranges
    from .wrap_skin import bend_turn

    (r,) = tab_ranges(project, wing, st)
    t = project.materials[project.spec.wing.materials.skin].thickness.measured
    return 1.0 / (t * bend_turn(st, 0.5 * (r[0] + r[1])))


def _ruler(strip: Polygon, end: np.ndarray, inward: np.ndarray, half: float) -> list:
    """Риски від кінця смужки ``end`` (точка на осі смужки) усередину, обрізані по смужці."""
    out = []
    across = np.array([1.0, 0.0])
    inner = strip.buffer(-0.5)
    for mm in range(1, RULER + 1):
        p = end + inward * mm
        h = half if mm % 5 == 0 else 0.45 * half
        cut = LineString([p - across * h, p + across * h]).intersection(inner)
        for g in getattr(cut, "geoms", [cut]):
            if g.geom_type == "LineString" and g.length > 1.0:
                out.append(np.asarray(g.coords))
    return out


def _web_piece(project: Project, wing: WingGeometry, y0: float, y1: float) -> Part2D | None:
    """Відрізок стінки W1-WEB-R між Y = y0…y1 (система деталі стінки — Y, Z моделі)."""
    from .spar_web import build_spar_web_parts

    pieces = [q.outline for q in build_spar_web_parts(project, wing) if q.id.startswith("W1-WEB-R")]
    if not pieces:
        return None
    cut = unary_union(pieces).intersection(box(y0, -1e5, y1, 1e5))
    if cut.is_empty:
        return None
    poly = max(getattr(cut, "geoms", [cut]), key=lambda g: g.area)
    if not isinstance(poly, Polygon):
        return None
    m = project.materials[project.spec.wing.materials.spar_web]
    label = fit_label("BEND-WEB", poly, MARK_H, prefer="center")
    return Part2D("BEND-WEB", m.id, poly, tuple(label), None, (), 1)


def make_bend_kit(project: Project, wing: WingGeometry) -> BendKit | None:
    from .foam_ribs import build_foam_rib_parts, tab_ranges
    from .wrap_skin import build_wrap_skin_parts, panel_stations

    sts = test_stations(project, wing)
    if not sts:
        return None
    ids = [st.id for st in sts]
    ribs = {r.id: r for r in build_foam_rib_parts(project, wing) if r.id in ids}
    skin = next(q for q in build_wrap_skin_parts(project, wing) if q.id == "W1-SKIN-R")
    # пази нервюр у розгортці — витягнуті вздовж контуру (Y); групи за X — по нервюрі, у
    # порядку проміжних станцій з виступами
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
    mine = [groups[tabbed.index(i)] for i in ids]
    xs = [float(np.mean([h.centroid.x for h in g])) for g in mine]
    x0, x1 = min(xs) - STRIP_MARGIN, max(xs) + STRIP_MARGIN
    xc = 0.5 * (x0 + x1)
    _, miny, _, maxy = skin.outline.bounds
    band = box(x0, miny - 1, x1, maxy + 1)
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
    half = 0.5 * (x1 - x0)
    lines += _ruler(strip, np.array([xc, sy0]), np.array([0.0, 1.0]), half)
    lines += _ruler(strip, np.array([xc, sy1]), np.array([0.0, -1.0]), half)
    depth = project.settings.foam.skin_neutral_depth
    text = engrave_safe(f"{sts[0].id} D{depth:.2f}")
    tw = text_width(text, MARK_H)
    # підпис уздовж смужки між нижнім пазом першої нервюри й лінією згину, збоку від неї
    # (посередині між нервюрами — паз стінки); поворот на 90° проти год.
    lo_slot = min(h.bounds[3] for h in mine[0])
    fold_y = 0.5 * (sy0 + sy1)
    y0 = 0.5 * (lo_slot + fold_y) - tw / 2
    xt = 0.5 * (xs[0] + xc) if len(xs) > 1 else xs[0] + STRIP_MARGIN / 2
    lines += [
        np.column_stack([xt + MARK_H / 2 - g[:, 1], y0 + g[:, 0]])
        for g in text_strokes(text, MARK_H)
    ]
    sid = f"BEND-{sts[0].id}"
    strip_part = Part2D(sid, skin.material, strip, tuple(lines), skin.grain_deg, (), 1)
    rib_parts = tuple(
        Part2D(r.id, r.material, r.outline, r.engrave, r.grain_deg, (), 1)
        for r in (ribs[i] for i in ids)
    )
    ys = [st.y for st in sts]
    web = _web_piece(project, wing, min(ys) - STRIP_MARGIN, max(ys) + STRIP_MARGIN)
    return BendKit(rib_parts, web, strip_part, sts, depth, per_mm(project, wing, sts[0]))
