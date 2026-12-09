"""Обгортальна обшивка крила foam_wrap (ADR-0008).

Одна розгортка на панель: від ЗК низу вздовж нижньої поверхні до носка, навколо
нього і вздовж верхньої поверхні до ЗК верху. Твірні з'єднують точки з однаковою часткою
довжини дуги окремо на нижній і верхній поверхні, тож лінія носка — одна твірна.

Довжина при згині (skin-unfold fix): лист зберігає довжину не по зовнішній поверхні, а на
глибині ``foam.skin_neutral_depth`` × товщина (перше збирання: верхня ЗК виходила на
10–15 мм за нижню, верхні пази — позаду виступів). Розгортка будується по зовнішній
поверхні, а потім уздовж країв (від лінії згину) кожен відрізок коротшає на
глибина × кут повороту контуру на ньому — довжина кривої, зсунутої всередину
(∫(1 − κ·d) ds); у носку, де радіус менший за глибину, — не до нуля.

Гравіювання (з внутрішнього боку — лист кладеться стороною зі скотчем донизу):
- лінія згину по носку;
- дві лінії початку скосу — біля нижньої й верхньої ЗК: там, де профіль стає тоншим за
  дві обшивки (але не ближче ``foam.te_glue_width`` до ЗК). На цій ділянці і низ, і верх
  сточуються на клин і клеяться між собою: ЗК гостра, як у профілю (задача 12).

Пази (задача 10): наскрізні, зверху й знизу (``foam.upper_tabs: false`` — лише знизу:
верх лягає на нервюри без пазів) на лінії кожної проміжної нервюри, під її
виступи (``foam_ribs.tab_range``): довжина виступу + посадка вздовж контуру, товщина
нервюри + посадка вздовж розмаху. Положення — на твірних розгортки: частка дуги
контуру однакова на всіх станціях панелі (той самий профіль), частка вздовж розмаху —
за Y станції.

Пази під виступи стінки лонжерона (задача 11): на лінії лонжерона, уздовж розмаху —
виступ + посадка, поперек — товщина стінки + посадка.

Запас верху (``foam.skin_te_allowance_upper``): верхня половина продовжена за ЗК на
стільки мм — свідомо задовга й підрізається під час сточування скосу (лінія скосу — на
своєму місці).

Права й ліва обшивки — дзеркальні окремі деталі (``…-R``/``…-L``): скотч на одному
боці листа, тож перевертати вирізану деталь не можна.

Система деталі: x — уздовж панелі, y — уздовж контуру профілю.
"""

from __future__ import annotations

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from ..config import Project
from ..config.models import SheetMaterial
from ..geometry import RibStation, WingGeometry
from .label import end_marks, fit_label
from .part import Part2D
from .unfold import unfold_ruled

N_SIDE = 120
"""Точок на кожній поверхні (низ і верх)."""
TOLERANCE = 0.5
BOTTOM_MARK = "BOTTOM"
"""Мітка нижньої половини розгортки (гравіюється з внутрішнього боку)."""
BOTTOM_MARK_H = 10.0
"""Висота мітки, мм (менше — якщо не вміщується між пазами); так само «IN»/«OUT»."""
END_ZONE = 60.0
"""Мітки IN/OUT обшивки — у межах стількох мм від кінця панелі."""


def _arc_resample(pts: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, pts[:, k]) for k in range(pts.shape[1])])


def wrap_curve_2d(st: RibStation, n_side: int = N_SIDE, te_trim: float = 0.0) -> np.ndarray:
    """Контур станції у фізичних координатах площини нервюри (u, w): ЗК низу → носок →
    ЗК верху (2·n_side − 1 точок, рівномірно за дугою окремо на низу й верху).

    ``te_trim`` — обрізати контур на стільки мм від ЗК (для 3D-тіла: у профілів із
    замкненою ЗК кінці низу й верху збігаються, і сітка тіла стає некоректною)."""
    af, c = st.airfoil, st.chord
    keep = af.x * c <= c - te_trim + 1e-12
    x_end = (c - te_trim) / c
    lo_y = np.append(af.lower[keep], np.interp(x_end, af.x, af.lower))
    up_y = np.append(af.upper[keep], np.interp(x_end, af.x, af.upper))
    xs = np.append(af.x[keep], x_end)
    lower = np.column_stack([xs[::-1] * c, lo_y[::-1] * c * st.v_scale])  # ЗК → ПК
    upper = np.column_stack([xs * c, up_y * c * st.v_scale])  # ПК → ЗК
    lo = _arc_resample(lower, n_side)
    up = _arc_resample(upper, n_side)
    return np.vstack([lo, up[1:]])


def neutral_depths(project: Project) -> tuple[float, float]:
    """(низ, верх): глибина, на якій лист зберігає довжину, у товщинах обшивки."""
    fs = project.settings.foam
    lo, up = fs.skin_neutral_depth_lower, fs.skin_neutral_depth_upper
    return (
        fs.skin_neutral_depth if lo is None else lo,
        fs.skin_neutral_depth if up is None else up,
    )


def neutral_edge(
    edge: np.ndarray, section: np.ndarray, depth: float | tuple[float, float], fold: int
) -> np.ndarray:
    """Край розгортки, укорочений на згин: відрізки краю ``edge`` (2D, ті самі індекси, що
    в ``section`` — контурі станції ``wrap_curve_2d``) коротшають на глибина × кут повороту
    контуру; точка згину ``fold`` лишається на місці, решта підсуваються до неї вздовж
    старого краю. ``depth`` — мм, або (низ, верх): відрізки до точки згину (нижня половина)
    — з першою, після — з другою; поворот у самій точці згину — навпіл."""
    lo, up = depth if isinstance(depth, tuple) else (depth, depth)
    if lo <= 0 and up <= 0:
        return edge
    seg = np.linalg.norm(np.diff(edge, axis=0), axis=1)
    s_old = np.concatenate([[0.0], np.cumsum(seg)])
    d = np.diff(section, axis=0)
    phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.diff(phi)  # поворот у вершинах 1..n−2
    # на відрізок — половина повороту в кожній з його вершин; контур іде ЗК низу → носок →
    # ЗК верху за годинниковою стрілкою: опуклі ділянки дають від'ємний поворот
    seg_turn = np.zeros_like(seg)
    seg_turn[:-1] += 0.5 * turn
    seg_turn[1:] += 0.5 * turn
    dep = np.where(np.arange(len(seg)) < fold, lo, up)
    new = np.maximum(seg + dep * seg_turn, 0.02 * seg)
    s_new = np.concatenate([[0.0], np.cumsum(new)])
    s_new = s_new - s_new[fold] + s_old[fold]  # лінія згину — на місці
    return np.column_stack([np.interp(s_new, s_old, edge[:, k]) for k in range(2)])


def bend_turn(st: RibStation, u_from: float | None = None) -> float:
    """Кут повороту контуру станції (рад) від нижньої поверхні на u_from (або від носка) до
    ЗК верху — скільки згину між місцем, де обшивка стоїть на виступах, і верхньою ЗК."""
    c = wrap_curve_2d(st, 2000)
    d = np.diff(c, axis=0)
    phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    le = 1999
    i0 = le if u_from is None else int(np.argmin(np.abs(c[: le + 1, 0] - u_from)))
    return float(abs(phi[-1] - phi[i0]))


def to_3d_physical(st: RibStation, uw: np.ndarray) -> np.ndarray:
    """Фізичні (u, w) площини нервюри → простір крила."""
    return st.origin + uw[:, :1] * np.array([1.0, 0.0, 0.0]) + uw[:, 1:2] * st.e_n


def wrap_curve(st: RibStation, n_side: int = N_SIDE) -> np.ndarray:
    """3D-контур станції: ЗК низу → носок → ЗК верху (2·n_side − 1 точок)."""
    return to_3d_physical(st, wrap_curve_2d(st, n_side))


def panel_stations(wing: WingGeometry, index: int) -> list[RibStation]:
    p = wing.panels[index]
    return [s for s in wing.stations if p.y0 - 1e-9 <= s.y <= p.y1 + 1e-9]


def wrap_station_curves(wing: WingGeometry) -> dict[str, list[np.ndarray]]:
    """Контури обшивки на всіх нервюрах панелі (для 3D-тіла)."""
    return {
        f"W{p.index + 1}-SKIN": [wrap_curve(st) for st in panel_stations(wing, p.index)]
        for p in wing.panels
    }


def _point_at(edge: np.ndarray, dist_from_end: float) -> np.ndarray:
    """Точка ламаної на відстані dist_from_end від її кінця (уздовж ламаної)."""
    rev = edge[::-1]
    seg = np.linalg.norm(np.diff(rev, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return np.array([np.interp(dist_from_end, s, rev[:, k]) for k in range(2)])


def _index_at_u(curve: np.ndarray, lo: int, hi: int, u: float) -> float:
    """Дробовий індекс точки контуру з координатою u на ділянці [lo, hi]."""
    seg = curve[lo : hi + 1, 0]
    idx = np.arange(lo, hi + 1, dtype=float)
    order = np.argsort(seg)
    return float(np.interp(u, seg[order], idx[order]))


def _at(edge: np.ndarray, k: float) -> np.ndarray:
    i = int(np.clip(np.floor(k), 0, len(edge) - 2))
    f = k - i
    return (1 - f) * edge[i] + f * edge[i + 1]


def _plane_frac(a3: np.ndarray, b3: np.ndarray, k: float, origin, normal) -> float:  # noqa: ANN001
    """Частка твірної k (від a3 до b3), на якій вона перетинає площину (origin, normal).

    Не (y − y0)/(y1 − y0): край панелі на зламі лежить у бісекторній площині, тож твірні
    різної довжини (над носком — довша, під — коротша), і та сама частка на верху й на низу
    — різні місця вздовж розмаху."""
    pa, pb = _at(a3, k), _at(b3, k)
    n = np.asarray(normal, dtype=float)
    return float(np.dot(np.asarray(origin) - pa, n) / np.dot(pb - pa, n))


def _plane_patch(
    a3: np.ndarray,
    b3: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    k0: float,
    k1: float,
    planes: tuple,  # ((origin, normal), (origin, normal))
) -> Polygon:
    """Як ``_patch``, але межі вздовж розмаху — площини в просторі моделі."""
    ks = np.linspace(k0, k1, 6)
    rows = []
    for o, n in planes:
        rows.append(
            [
                (1 - t) * _at(a2, k) + t * _at(b2, k)
                for k in ks
                for t in (_plane_frac(a3, b3, k, o, n),)
            ]
        )
    return Polygon(np.vstack([rows[0], rows[1][::-1]])).buffer(0)


def tab_slots(
    project: Project,
    wing: WingGeometry,
    sts: list[RibStation],
    a3: np.ndarray,
    b3: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
) -> list[Polygon]:
    """Наскрізні пази під виступи нервюр у системі розгортки (a2 — перша станція панелі,
    b2 — остання; a3, b3 — ті самі краї в просторі моделі): на площині нервюри."""
    from .foam_ribs import side_range, tab_ranges

    wm = project.spec.wing.materials
    skin = project.materials[wm.skin]
    assert isinstance(skin, SheetMaterial)
    cl = skin.laser.fit_clearance
    out = []
    for st in sts[1:-1]:
        rib = project.materials[wm.heavy_rib if st.heavy else wm.rib]
        assert isinstance(rib, SheetMaterial)
        w = rib.thickness.measured + cl
        normal = np.cross([1.0, 0.0, 0.0], st.e_n)  # площина нервюри: вісь u і вісь v
        curve = wrap_curve_2d(st)
        le = N_SIDE - 1
        for r, (lo, hi) in (
            (r, side)
            for r in tab_ranges(project, wing, st)
            for side in _side_ranges(project, le, len(curve) - 1)
        ):  # низ, верх
            rs = side_range(project, r, lower=lo == 0)
            u0, u1 = rs[0] - cl / 2, rs[1] + cl / 2
            k0, k1 = sorted((_index_at_u(curve, lo, hi, u0), _index_at_u(curve, lo, hi, u1)))
            ks = np.linspace(k0, k1, 6)
            side_a, side_b = [], []
            for k in ks:
                pa, pb = _at(a2, k), _at(b2, k)
                d = (pb - pa) / np.linalg.norm(pb - pa)
                t = _plane_frac(a3, b3, k, st.origin, normal)
                c = (1 - t) * pa + t * pb
                side_a.append(c - d * w / 2)
                side_b.append(c + d * w / 2)
            out.append(Polygon(np.vstack([side_a, side_b[::-1]])).buffer(0))
    return out


def end_notches(
    project: Project,
    wing: WingGeometry,
    panel: int,
    sts: list[RibStation],
    a3: np.ndarray,
    b3: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
) -> list[Polygon]:
    """Відкриті вирізи від краю обшивки під виступи торцевих нервюр стику (modular-wing/02).

    Торцева нервюра перпендикулярна панелі й відсунута від площини стику (край обшивки) на
    ``joint_setback``; закритий паз лишив би до краю 0.3–2.5 мм піни, тож виріз відкритий:
    від краю (з запасом за край) до внутрішньої грані нервюри + посадка, уздовж твірних
    розгортки (вони зберігають довжину)."""
    from .foam_ribs import is_joint_rib, joint_setback, side_range, tab_ranges

    wm = project.spec.wing.materials
    skin = project.materials[wm.skin]
    rib = project.materials[wm.heavy_rib]
    assert isinstance(skin, SheetMaterial) and isinstance(rib, SheetMaterial)
    cl = skin.laser.fit_clearance
    p = wing.panels[panel]
    out = []
    ends = [(sts[0], a3, b3, a2, b2, p.e_s)]
    if panel < len(wing.panels) - 1:
        ends.append((sts[-1], b3, a3, b2, a2, -p.e_s))
    for st, e3, f3, e2, f2, e_in in ends:
        if not is_joint_rib(st):
            continue
        depth = joint_setback(project, wing, st) + rib.thickness.measured + cl
        curve = wrap_curve_2d(st)
        le = N_SIDE - 1
        for r in tab_ranges(project, wing, st):
            for lo, hi in _side_ranges(project, le, len(curve) - 1):  # низ, верх
                rs = side_range(project, r, lower=lo == 0)
                u0, u1 = rs[0] - cl / 2, rs[1] + cl / 2
                k0, k1 = sorted((_index_at_u(curve, lo, hi, u0), _index_at_u(curve, lo, hi, u1)))
                inner, outer = [], []
                for k in np.linspace(k0, k1, 6):
                    e, f = _at(e3, k), _at(f3, k)
                    g = (f - e) / np.linalg.norm(f - e)
                    s = (depth - float(np.dot(e - st.origin, e_in))) / float(np.dot(g, e_in))
                    e2k, f2k = _at(e2, k), _at(f2, k)
                    d2 = (f2k - e2k) / np.linalg.norm(f2k - e2k)
                    outer.append(e2k - d2 * 1.0)  # за край — виріз відкритий
                    inner.append(e2k + d2 * s)
                out.append(Polygon(np.vstack([outer, inner[::-1]])).buffer(0))
    return out


def _side_ranges(project: Project, le: int, last: int) -> list[tuple[int, int]]:
    """Ділянки контуру з пазами: низ (0…le) завжди, верх (le…last) — якщо
    ``foam.upper_tabs``."""
    from .foam_ribs import tab_sides

    return [(0, le) if lower else (le, last) for lower in tab_sides(project)]


def _extend_end(edge: np.ndarray, dist: float) -> np.ndarray:
    """Край розгортки з останньою точкою (ЗК верху), відсунутою далі вздовж останнього
    відрізка на ``dist`` мм."""
    if dist <= 0:
        return edge
    out = edge.copy()
    d = out[-1] - out[-2]
    out[-1] = out[-1] + d / np.linalg.norm(d) * dist
    return out


def _patch(a2: np.ndarray, b2: np.ndarray, k0: float, k1: float, ta: float, tb: float) -> Polygon:
    """Ділянка розгортки між дробовими індексами контуру k0..k1 і частками розмаху ta..tb
    (твірні прямі: точка = (1 − t)·a2(k) + t·b2(k))."""
    ks = np.linspace(k0, k1, 6)
    lo = [(1 - ta) * _at(a2, k) + ta * _at(b2, k) for k in ks]
    hi = [(1 - tb) * _at(a2, k) + tb * _at(b2, k) for k in ks]
    return Polygon(np.vstack([lo, hi[::-1]])).buffer(0)


def web_slots(
    project: Project,
    wing: WingGeometry,
    panel: int,
    sts: list[RibStation],
    a3,
    b3,
    a2,
    b2,  # noqa: ANN001
) -> list[Polygon]:
    """Наскрізні пази під виступи стінки лонжерона на панелі (система розгортки): уздовж
    розмаху — між площинами кінців виступу (⟂ панелі)."""
    from .spar_web import tab_span, web_tabs

    wm = project.spec.wing.materials
    skin = project.materials[wm.skin]
    web = project.materials[wm.spar_web]
    assert isinstance(skin, SheetMaterial) and isinstance(web, SheetMaterial)
    cl = skin.laser.fit_clearance
    half_w = 0.5 * (web.thickness.measured + cl)
    p = wing.panels[panel]
    dt = 0.5 * cl / p.length
    e_s = p.e_s
    out = []
    for tab in web_tabs(project, wing):
        if tab.panel != panel:
            continue
        tc = 0.5 * (tab.t0 + tab.t1)
        st = min(sts, key=lambda s: abs(p.t_of_y(s.y) - tc))  # той самий профіль, масштаб хорди
        curve = wrap_curve_2d(st)
        u = wing.spar_position * st.chord
        le = N_SIDE - 1
        for lo, hi in _side_ranges(project, le, len(curve) - 1):  # низ (коротший), верх
            k0, k1 = sorted(
                (_index_at_u(curve, lo, hi, u - half_w), _index_at_u(curve, lo, hi, u + half_w))
            )
            t0, t1 = tab_span(project, wing, tab, lower=lo == 0)
            planes = ((p.le_point(t0 - dt), e_s), (p.le_point(t1 + dt), e_s))
            out.append(_plane_patch(a3, b3, a2, b2, k0, k1, planes))
    return out


def bevel_lengths(project: Project, st: RibStation) -> tuple[float, float]:
    """(низ, верх): довжина скосу від ЗК уздовж зовнішнього контуру станції, мм — до
    місця, де товщина профілю = 2 обшивки (обидві обшивки сточуються до середини), але не
    менше ``foam.te_glue_width``."""
    skin = project.materials[project.spec.wing.materials.skin]
    assert isinstance(skin, SheetMaterial)
    af, c = st.airfoil, st.chord
    th = af.thickness() * c * st.v_scale
    thin = af.x[(th < 2 * skin.thickness.measured) & (af.x > 0.3)]
    x_meet = float(thin.min()) * c if thin.size else c
    curve = wrap_curve_2d(st)
    le = N_SIDE - 1
    out = []
    for side in (curve[: le + 1], curve[le:][::-1]):  # від ЗК низу / ЗК верху до носка
        k = int(np.argmax(side[:, 0] <= x_meet)) if (side[:, 0] <= x_meet).any() else 0
        out.append(max(project.settings.foam.te_glue_width, length_of(side[: k + 1])))
    return out[0], out[1]


def length_of(pts: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _point_from_start(edge: np.ndarray, dist: float) -> np.ndarray:
    """Точка ламаної на відстані dist від її початку (уздовж ламаної)."""
    return _point_at(edge[::-1], dist)


def build_wrap_skin_parts(project: Project, wing: WingGeometry) -> list[Part2D]:
    skin = project.materials[project.spec.wing.materials.skin]
    assert isinstance(skin, SheetMaterial)
    th = project.settings.parts.engrave_text_height
    grain = None if skin.grain == "none" else 0.0
    parts = []
    for p in wing.panels:
        sts = panel_stations(wing, p.index)
        a3, b3 = wrap_curve(sts[0]), wrap_curve(sts[-1])
        unf = unfold_ruled(a3, b3)
        a2, b2 = unf.a.copy(), unf.b.copy()

        # розгортку показуємо з внутрішнього боку (скотч знизу): якщо розкладка зберегла
        # орієнтацію «назовні = вгору», віддзеркалюємо
        k = N_SIDE // 2  # середина нижньої поверхні
        n_out = -sts[0].e_n  # назовні від нижньої поверхні — униз
        s3 = np.dot(np.cross(b3[k] - a3[k], a3[k + 1] - a3[k]), n_out)
        d1, d2 = b2[k] - a2[k], a2[k + 1] - a2[k]
        s2 = d1[0] * d2[1] - d1[1] * d2[0]
        if s3 * s2 > 0:
            a2[:, 1] *= -1
            b2[:, 1] *= -1

        # згин: лист зберігає довжину на глибині skin_neutral_depth × товщина (окремо для
        # нижньої й верхньої половини — від лінії згину)
        t_skin = skin.thickness.measured
        d_lo, d_up = neutral_depths(project)
        depth = (d_lo * t_skin, d_up * t_skin)
        le_i = N_SIDE - 1
        a2 = neutral_edge(a2, wrap_curve_2d(sts[0]), depth, le_i)
        b2 = neutral_edge(b2, wrap_curve_2d(sts[-1]), depth, le_i)
        # запас верху за ЗК — підрізається на скосі
        allow = project.settings.foam.skin_te_allowance_upper
        a2, b2 = _extend_end(a2, allow), _extend_end(b2, allow)

        poly = Polygon(np.vstack([a2, b2[::-1]])).buffer(0)
        slots = (
            tab_slots(project, wing, sts, a3, b3, a2, b2)
            + web_slots(project, wing, p.index, sts, a3, b3, a2, b2)
            + end_notches(project, wing, p.index, sts, a3, b3, a2, b2)
        )
        if slots:
            poly = poly.difference(unary_union(slots))
        le = N_SIDE - 1
        fold = np.vstack([a2[le], b2[le]])
        # лінії скосу: верх — від кінця контуру, низ — від початку (контур: ЗК низ → носок →
        # ЗК верх); на кожному краї панелі — своя довжина (хорда звужується)
        (lo_a, up_a), (lo_b, up_b) = bevel_lengths(project, sts[0]), bevel_lengths(project, sts[-1])
        bevel = np.vstack([_point_at(a2, up_a + allow), _point_at(b2, up_b + allow)])
        bevel_lo = np.vstack([_point_from_start(a2, lo_a), _point_from_start(b2, lo_b)])

        # нижня й верхня половини розгортки (до лінії згину і після) — для міток
        halves = [_patch(a2, b2, 0, le, 0.0, 1.0), _patch(a2, b2, le, len(a2) - 1, 0.0, 1.0)]

        minx, miny = poly.bounds[0], poly.bounds[1]
        poly = affinity.translate(poly, -minx, -miny)
        lines = [ln - [minx, miny] for ln in (fold, bevel, bevel_lo)]
        halves = [affinity.translate(h, -minx, -miny).intersection(poly) for h in halves]

        pid = f"W{p.index + 1}-SKIN"
        warnings = []
        if unf.max_error > TOLERANCE:
            warnings.append(
                f"{pid}: поверхня не розгортається точно (похибка {unf.max_error:.2f} мм) — "
                "обшивку доведеться підгонити"
            )

        def marks(
            name: str, lo: Polygon, up: Polygon, root_left: bool, warnings: list[str] = warnings
        ) -> tuple[np.ndarray, ...]:
            """«BOTTOM» великим на нижній половині (туди спершу стінка й нервюри), по боках —
            «IN» біля кінця до кореня й «OUT» до законцівки (як на стінці лонжерона); ID — на
            верхній (її загинають і надягають зверху)."""
            bottom = fit_label(BOTTOM_MARK, lo, BOTTOM_MARK_H, prefer="center")
            if not bottom:
                warnings.append(f"{name}: мітка «{BOTTOM_MARK}» не вміщується — не гравіюється")
            avoid = unary_union([LineString(s) for s in bottom]) if bottom else None
            span = lo.bounds[2] - lo.bounds[0]
            ends = end_marks(lo, root_left, BOTTOM_MARK_H, min(END_ZONE, span / 3), avoid)
            if len(ends) < 2:
                warnings.append(f"{name}: мітки IN/OUT не вміщуються — не гравіюються")
            return (
                *bottom,
                *(s for m in ends for s in m),
                *fit_label(name, up, th, prefer="center"),
            )

        # корінь панелі — край a2 (перша станція)
        root_left = float(np.mean(a2[:, 0])) < float(np.mean(b2[:, 0]))
        rmarks = marks(pid + "-R", *halves, root_left)
        # ліва — дзеркало (x → −x), щоб скотч лишився з того самого боку листа
        lpoly = affinity.scale(poly, -1.0, 1.0, origin=(0, 0))
        lmin = lpoly.bounds[0]
        lpoly = affinity.translate(lpoly, -lmin, 0)
        llines = [np.column_stack([-ln[:, 0] - lmin, ln[:, 1]]) for ln in lines]
        lhalves = [
            affinity.translate(affinity.scale(h, -1.0, 1.0, origin=(0, 0)), -lmin, 0)
            for h in halves
        ]
        lmarks = marks(pid + "-L", *lhalves, not root_left)
        warns = tuple(warnings)
        right = Part2D(pid + "-R", skin.id, poly, (*lines, *rmarks), grain, warns, 1)
        left = Part2D(pid + "-L", skin.id, lpoly, (*llines, *lmarks), grain, warns, 1)
        parts += [right, left]
    return parts
