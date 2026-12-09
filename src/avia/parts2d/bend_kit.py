"""Пробний набір згину обшивки (skin-unfold): дві нервюри, шматок стінки лонжерона й смужка
обшивки.

Перевірка розгортки до різання всієї обшивки: смужка — шматок розгортки першої панелі між
двома сусідніми проміжними нервюрами з виступами (з запасом ``STRIP_MARGIN`` за кожною), з
їхніми пазами, пазами під виступи стінки між ними, лінією згину й лініями скосу — як у
справжній обшивці, з поточними глибинами згину низу й верху (``foam.skin_neutral_depth``,
``_lower``, ``_upper``). Широка смужка гнеться, як лист
обшивки (пластина), а не як вузька балка — вузька смужка з тим самим скотчем показала
інакше, ніж повна обшивка. Шматок стінки — той самий відрізок стінки W1-WEB-R з прорізами
«у замок» під обидві нервюри й виступами.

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
``calibration.yaml → bend_tests``. Якщо сусідньої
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
MARK_H = 2.5


@dataclass(frozen=True)
class BendKit:
    ribs: tuple[Part2D, ...]
    """Нервюри набору (дві сусідні; одна — якщо сусідньої з виступами немає)."""
    web: Part2D | None
    """Шматок стінки лонжерона між нервюрами (None — стінки немає)."""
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
    from .wrap_skin import build_wrap_skin_parts, neutral_depths, panel_stations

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
    d_lo, d_up = neutral_depths(project)
    k_lo, k_up = side_per_mm(project, wing, sts[0], d_lo, d_up)
    allow = project.settings.foam.skin_te_allowance_upper
    tag = f" +{allow:g}" if allow > 0 else ""
    text = engrave_safe(f"{sts[0].id} {depth_label(d_lo, d_up)}{tag}")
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
    return BendKit(rib_parts, web, strip_part, sts, d_lo, d_up, k_lo, k_up, allow)
