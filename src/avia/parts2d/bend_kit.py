"""Пробний набір згину обшивки (skin-unfold): дві нервюри, шматок стінки лонжерона й
смужка обшивки.

Перевірка розгортки до різання всієї обшивки: смужка — шматок розгортки першої панелі
завширшки ``foam.bend_strip_width`` уздовж розмаху біля першої проміжної нервюри з
виступами, з лінією згину й лініями скосу — як у справжній обшивці, з поточними глибинами
згину низу й верху (``foam.skin_neutral_depth``, ``_lower``, ``_upper``). Нервюр дві — копії
тієї нервюри (…a, …b) на ``foam.bend_rib_inset`` від країв смужки, з пазами під них (копії
її пазів, зсунуті вздовж розмаху); пази під виступи стінки — якщо потрапили в смужку.
Смужка вужча за крок нервюр — щоб не витрачати матеріал, — але спирається на нервюри з
обох боків і гнеться, як лист обшивки (пластина), а не як вузька балка: вузька смужка
(26 мм) показала інакше, ніж повна обшивка. Шматок стінки — відрізок стінки W1-WEB-R тієї
самої ширини з прорізами «у замок» під обидві нервюри.

Збирання — як у крилі: стінку — у нижні пази смужки, нервюри — у прорізи стінки й нижні
пази смужки, загнути по носку (скотч — як на обшивці). Верхні пази мають сісти на верхні
виступи, а кінці біля ЗК — зійтися; без верхніх виступів (``foam.upper_tabs: false``) верх
лягає на нервюри, а верхній кінець виходить за нижній на запас
``foam.skin_te_allowance_upper`` (гравіюється на смужці як +N).

Без лінійок на кінцях: кінці біля ЗК сточуються на скіс під склейку, гравіювання там не
видно. Два виміри звичайною лінійкою, коли нижні пази сидять на нижніх виступах:
``fold_offset`` — на скільки лінія згину лягла за найпередню точку носка на верх (на низ —
мінус): уточнює глибину нижньої половини; ``delta`` — на скільки верхній кінець виходить за
нижній біля ЗК (не доходить — мінус): разом з першим — глибину верхньої. Обидва — у
``calibration.yaml → bend_tests``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from ..config import Project
from ..geometry import RibStation, StationKind, WingGeometry
from .comb import engrave_safe
from .font import text_strokes, text_width
from .label import fit_label
from .part import Part2D

MARK_H = 2.5


@dataclass(frozen=True)
class BendKit:
    ribs: tuple[Part2D, ...]
    """Дві копії нервюри ``station`` (…a, …b) — на ``foam.bend_rib_inset`` від країв
    смужки."""
    web: Part2D | None
    """Шматок стінки лонжерона завширшки зі смужку, з прорізами під обидві нервюри (None —
    стінки немає)."""
    strip: Part2D
    stations: tuple[RibStation, ...]
    depth_lower: float
    """Глибина нижньої половини, з якою вирізано смужку."""
    depth_upper: float
    """Глибина верхньої половини, з якою вирізано смужку."""
    per_mm_lower: float
    """На скільки змінити глибину низу на 1 мм зайвої довжини від нижнього виступу до лінії
    згину (``side_per_mm``)."""
    per_mm_upper: float
    """На скільки змінити глибину верху на 1 мм зайвої довжини від лінії згину до верхньої
    ЗК."""
    te_allowance: float = 0.0
    """Запас верху за ЗК, з яким вирізано смужку, мм: верхній кінець має вийти за нижній
    саме на стільки."""

    @property
    def label(self) -> str:
        return depth_label(self.depth_lower, self.depth_upper)

    @property
    def station(self) -> RibStation:
        return self.stations[0]

    @property
    def frame(self) -> tuple[Part2D, ...]:
        """Нервюри й стінка — усе, що ріжеться не з обшивки."""
        return (*self.ribs, *((self.web,) if self.web else ()))


def depth_label(d_lo: float, d_up: float) -> str:
    """D<глибина> або D<низ>/<верх> — гравіюється на смужці."""
    if abs(d_lo - d_up) < 5e-3:
        return f"D{d_lo:.2f}"
    return f"D{d_lo:.2f}/{d_up:.2f}"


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


def side_lengths(
    project: Project, wing: WingGeometry, st: RibStation, d_lo: float, d_up: float
) -> tuple[float, float]:
    """(від нижнього виступу до лінії згину, від лінії згину до верхньої ЗК), мм — як у
    розгортці з глибинами низу ``d_lo`` і верху ``d_up`` (у товщинах)."""
    from .foam_ribs import tab_ranges
    from .wrap_skin import N_SIDE, _index_at_u, neutral_edge, wrap_curve_2d

    (r,) = tab_ranges(project, wing, st)
    t = project.materials[project.spec.wing.materials.skin].thickness.measured
    c = wrap_curve_2d(st)
    le = N_SIDE - 1
    e = neutral_edge(c.copy(), c, (d_lo * t, d_up * t), le)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))])
    k_tab = _index_at_u(c, 0, le, 0.5 * (r[0] + r[1]))
    return float(s[le] - np.interp(k_tab, np.arange(len(s)), s)), float(s[-1] - s[le])


def side_per_mm(
    project: Project, wing: WingGeometry, st: RibStation, d_lo: float, d_up: float
) -> tuple[float, float]:
    """(низ, верх): на скільки змінити глибину на 1 мм зайвої довжини половини — за самою
    розгорткою (чисельна похідна): біля гострого носка вкорочення обмежене, тож довжина
    реагує на глибину слабше, ніж товщина × кут згину."""
    h = 0.05

    def rate(side: int, d: float) -> float:
        a, b = max(0.0, d - h), min(2.0, d + h)
        la = side_lengths(project, wing, st, *((a, d_up) if side == 0 else (d_lo, a)))[side]
        lb = side_lengths(project, wing, st, *((b, d_up) if side == 0 else (d_lo, b)))[side]
        return 1.0 / max(abs(lb - la) / (b - a), 1e-6)

    return rate(0, d_lo), rate(1, d_up)


def _web_piece(
    project: Project, wing: WingGeometry, y: float, half: float, offset: float
) -> Part2D | None:
    """Відрізок стінки W1-WEB-R між Y = y ± half (система деталі стінки — Y, Z моделі), з
    прорізами «у замок» не на станції ``y``, а на y ± offset — під дві копії її нервюри.
    Виступи стінки, що потрапили у відрізок, лишаються."""
    from .spar_web import build_spar_web_parts

    pieces = [q.outline for q in build_spar_web_parts(project, wing) if q.id.startswith("W1-WEB-R")]
    if not pieces:
        return None
    web = unary_union(pieces)

    def part(a: float, b: float) -> Polygon | None:
        cut = web.intersection(box(a, -1e5, b, 1e5))
        if cut.is_empty:
            return None
        g = max(getattr(cut, "geoms", [cut]), key=lambda g: g.area)
        return g if isinstance(g, Polygon) else None

    poly = part(y - half, y + half)
    near = part(y - 8.0, y + 8.0)  # проріз станції y і стінка по боках
    if poly is None or near is None:
        return None
    # проріз — те, чого бракує відрізку до опуклої оболонки (верх і низ стінки між сусідніми
    # станціями — прямі)
    gap = near.convex_hull.difference(near)
    slot = unary_union([g for g in getattr(gap, "geoms", [gap]) if g.area > 1.0])
    if not slot.is_empty:
        poly = poly.union(slot).difference(
            unary_union([affinity.translate(slot, d) for d in (-offset, offset)])
        )
        if not isinstance(poly, Polygon):
            poly = max(poly.geoms, key=lambda g: g.area)
    m = project.materials[project.spec.wing.materials.spar_web]
    label = fit_label("BEND-WEB", poly, MARK_H, prefer="center")
    return Part2D("BEND-WEB", m.id, poly, tuple(label), None, (), 1)


def make_bend_kit(project: Project, wing: WingGeometry) -> BendKit | None:
    from .foam_ribs import build_foam_rib_parts, tab_ranges
    from .wrap_skin import build_wrap_skin_parts, neutral_depths, panel_stations

    st0 = test_station(project, wing)
    if st0 is None:
        return None
    fs = project.settings.foam
    rib = next(r for r in build_foam_rib_parts(project, wing) if r.id == st0.id)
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
    mine = groups[tabbed.index(st0.id)]
    xc = float(np.mean([h.centroid.x for h in mine]))
    half = 0.5 * fs.bend_strip_width
    # дві копії нервюри st0 — на bend_rib_inset від країв смужки; пази — копії її пазів,
    # зсунуті вздовж розмаху (за ±offset звуження хорди змінює їх на соті міліметра)
    offset = half - fs.bend_rib_inset
    x0, x1 = xc - half, xc + half
    _, miny, _, maxy = skin.outline.bounds
    band = box(x0, miny - 1, x1, maxy + 1)
    strip = Polygon(skin.outline.exterior).intersection(band)
    if not isinstance(strip, Polygon):
        strip = max(strip.geoms, key=lambda g: g.area)
    others = [h for h in holes if all(h is not g for g in rib_holes)]  # пази стінки
    cuts = [affinity.translate(h, d) for h in mine for d in (-offset, offset)] + others
    strip = strip.difference(unary_union(cuts))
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
    d_lo, d_up = neutral_depths(project)
    k_lo, k_up = side_per_mm(project, wing, st0, d_lo, d_up)
    allow = fs.skin_te_allowance_upper
    tag = f" +{allow:g}" if allow > 0 else ""
    text = engrave_safe(f"{st0.id} {depth_label(d_lo, d_up)}{tag}")
    tw = text_width(text, MARK_H)
    # підпис уздовж смужки між нижніми пазами й лінією згину, посередині між нервюрами;
    # поворот на 90° проти год.
    lo_slot = min(h.bounds[3] for h in mine)
    fold_y = 0.5 * (sy0 + sy1)
    y0 = 0.5 * (lo_slot + fold_y) - tw / 2
    lines += [
        np.column_stack([xc + MARK_H / 2 - g[:, 1], y0 + g[:, 0]])
        for g in text_strokes(text, MARK_H)
    ]
    strip_part = Part2D(f"BEND-{st0.id}", skin.material, strip, tuple(lines), skin.grain_deg, (), 1)
    rib_parts = tuple(
        Part2D(f"{rib.id}{s}", rib.material, rib.outline, rib.engrave, rib.grain_deg, (), 1)
        for s in "ab"
    )
    web = _web_piece(project, wing, st0.y, half, offset)
    return BendKit(rib_parts, web, strip_part, (st0,), d_lo, d_up, k_lo, k_up, allow)
