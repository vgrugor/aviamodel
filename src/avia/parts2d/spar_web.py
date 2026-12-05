"""Стінка лонжерона крила foam_wrap (ADR-0008): XPS «у замок» з нервюрами, Z-стики.

Стінка стоїть на ``foam.spar_position`` хорди, між внутрішніми поверхнями обшивки, і
лежить у вертикальній площині вздовж розмаху. Злам V повертає крило саме в цій
площині, тож уся стінка від законцівки до законцівки — плоска «галочка» (зсув лінії
лонжерона по X через звуження — частки міліметра, ним нехтуємо).

Система деталі: (Y, Z) моделі (розмах і висота), стінка обох половин крила разом.
Верх і низ стінки — верх і низ тіла нервюри на лінії стінки на кожній станції,
лінійно між станціями: стінка точно збігається з нервюрами.

З'єднання з нервюрами «у замок»: стінка має проріз зверху до середини, нервюра —
знизу до середини (стінка першою стає в пази низу обшивки, нервюри опускаються згори);
ширина прорізу = товщина нервюри + посадка; нервюри зламу й кореня подвійні.

Виступи (задача 11): зверху й знизу стінки до зовнішньої поверхні профілю, у наскрізні
пази обшивки; посередині кожного прольоту між нервюрами (``foam.spar_tab_pitch`` > 0 —
рідше), симетрично на обох половинах; якщо посередині стик стінки — поруч, поза стиком.

Модулі панелей (modular-wing/01): стінка ріжеться рівно по стиках обшивки — кожна панель
кожної половини (W1-R, W1-L, W2-R, …) має свою стінку й збирається окремо. Біля стику
(корінь, злам) стінка закінчується за ``foam.key_length`` від площини стику — між обшивками
лишається кишеня під ключ стику; нервюри в кишені — без прорізу «у замок».

Якщо стінка модуля довша за поле лазера — вона ріжеться на частини Z-стиками (ступінь на
середині висоти, довжина ``Z_STEP``), посередині прольоту між нервюрами і не ближче
``foam.spar_joint_offset`` від стиків обшивки.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..config import Project
from ..config.models import SheetMaterial
from ..geometry import RibStation, StationKind, WingGeometry
from ..nesting import usable_sheet
from .foam_ribs import foam_rib_body, joint_setback, web_slot_bounds
from .font import text_strokes, text_width
from .label import fit_label
from .part import Part2D, drop_slivers

Z_STEP = 16.0
"""Довжина ступеня Z-стику вздовж стінки, мм."""
MARK_H = 2.5
BIG = 1e5


def _sheet(project: Project, mid: str) -> SheetMaterial:
    m = project.materials[mid]
    assert isinstance(m, SheetMaterial)
    return m


def web_profile(
    project: Project, wing: WingGeometry
) -> list[tuple[RibStation, float, float, float, float]]:
    """Для правої половини: рядки станцій на лінії стінки (див. коментар нижче)."""
    out = []
    for st in wing.stations:
        body, u = foam_rib_body(project, wing, st)
        if body.is_empty:
            continue
        col = body.intersection(LineString([(u, -BIG), (u, BIG)]))
        if col.is_empty:
            continue
        lo, mid, hi = web_slot_bounds(body, u)
        pts = st.origin + np.outer([u, u, u], [1.0, 0, 0]) + np.outer([lo, mid, hi], st.e_n)
        # (станція, Y середини, Z низу, Z середини, Z верху, Y низу, Y верху,
        #  напрям нервюри в (Y, Z)); на вусі з V нервюра нахилена — Y низу й верху різні
        out.append(
            (
                st,
                float(pts[1][1]),
                float(pts[0][2]),
                float(pts[1][2]),
                float(pts[2][2]),
                float(pts[0][1]),
                float(pts[2][1]),
                (float(st.e_n[1]), float(st.e_n[2])),
            )
        )
    return out


def _mirror(prof):  # noqa: ANN001, ANN202
    """Дзеркало правої половини (без кореня, який спільний)."""
    left = [
        (st, -y, lo, mid, hi, -ylo, -yhi, (-en[0], en[1]))
        for st, y, lo, mid, hi, ylo, yhi, en in reversed(prof)
        if y > 1e-9
    ]
    return left + prof


def _joint_positions(  # noqa: ANN001
    project: Project, prof, max_len: float, y_start: float | None = None, y_end: float | None = None
) -> list[float]:
    """Жадібно: найдальший допустимий стик у межах max_len від початку частини (стінка — від
    ``y_start`` до ``y_end``, за замовчуванням — від першої до останньої станції)."""
    ys = [y for _, y, *_ in prof]
    zs = [mid for *_, mid, _ in prof]
    skin_joints = [0.0] + [y for st, y, *_ in prof if st.kind is StationKind.brk]
    offset = project.settings.foam.spar_joint_offset

    def arc(a: float, b: float) -> float:
        yy = np.linspace(a, b, 200)
        zz = np.interp(yy, ys, zs)
        return float(np.sum(np.hypot(np.diff(yy), np.diff(zz))))

    candidates = []
    for (_, y0, *_), (_, y1, *_) in zip(prof, prof[1:], strict=False):
        yc = 0.5 * (y0 + y1)
        if (y1 - y0) < 2 * Z_STEP:
            continue  # проліт закороткий для ступеня
        if all(abs(yc - j) >= offset for j in skin_joints):
            candidates.append(yc)

    joints = []
    start = ys[0] if y_start is None else y_start
    end = ys[-1] if y_end is None else y_end
    while arc(start, end) > max_len:
        reach = [c for c in candidates if c > start + 1 and arc(start, c + Z_STEP / 2) <= max_len]
        if not reach:
            raise ValueError(
                "стінку лонжерона неможливо поділити: між допустимими місцями стиків "
                f"довше за {max_len:.0f} мм — зменште spar_joint_offset або крок нервюр"
            )
        start = max(reach)
        joints.append(start)
    return joints


def _max_len(project: Project, web: SheetMaterial) -> float:
    W, _ = usable_sheet(web, project.spec.laser.bed)
    nest = project.settings.nesting
    return W - 2 * nest.sheet_margin - nest.part_spacing - 2.0


@dataclass(frozen=True)
class WebTab:
    """Виступ стінки на правій половині (ліва — дзеркальна)."""

    panel: int
    """Індекс панелі."""
    t0: float
    t1: float
    """Межі виступу — параметр уздовж панелі."""


def web_point(wing: WingGeometry, panel: int, t: float, w: float) -> np.ndarray:
    """Точка площини стінки: на лінії лонжерона панелі при параметрі t, висота w уздовж
    нормалі панелі."""
    p = wing.panels[panel]
    u = wing.spar_position * p.chord(t)
    return p.le_point(t) + np.array([u, 0.0, 0.0]) + w * p.e_n


def surface_w(wing: WingGeometry, panel: int, t: float) -> tuple[float, float]:
    """(низ, верх) зовнішньої поверхні профілю на лінії лонжерона, уздовж нормалі панелі."""
    p = wing.panels[panel]
    af, c = p.airfoil(t), p.chord(t)
    xs = wing.spar_position
    return float(np.interp(xs, af.x, af.lower)) * c, float(np.interp(xs, af.x, af.upper)) * c


def joint_s(wing: WingGeometry) -> list[float]:
    """Стики панелей уздовж розмаху (довжина вздовж панелей від кореня): корінь і злами."""
    out, s = [0.0], 0.0
    for p in wing.panels[:-1]:
        s += p.length
        out.append(s)
    return out


def key_length(project: Project, wing: WingGeometry) -> float:
    """Довжина кишені під ключ від площини стику, мм (0 — без кишень)."""
    return project.settings.foam.key_length


def in_pocket(project: Project, wing: WingGeometry, st: RibStation) -> bool:
    """Нервюра в кишені під ключ: стінки тут немає — нервюра без прорізу «у замок»."""
    k = key_length(project, wing)
    if k <= 0:
        return False
    if st.kind in (StationKind.root, StationKind.brk):
        return True
    rib = _sheet(project, project.spec.wing.materials.rib).thickness.measured
    return any(abs(st.s - sj) < k + rib / 2 + 1.0 for sj in joint_s(wing))


def pocket_range(project: Project, wing: WingGeometry, panel: int) -> tuple[float, float]:
    """(Y початку, Y кінця) стінки модуля панелі на правій половині."""
    k = key_length(project, wing)
    p = wing.panels[panel]
    last = panel == len(wing.panels) - 1
    return p.y0 + k * math.cos(p.gamma), p.y1 - (0.0 if last else k * math.cos(p.gamma))


def _panel_prof(prof, wing: WingGeometry, panel: int):  # noqa: ANN001, ANN202
    p = wing.panels[panel]
    return [row for row in prof if p.y0 - 1e-9 <= row[1] <= p.y1 + 1e-9]


def module_joints(project: Project, wing: WingGeometry) -> dict[int, list[float]]:
    """Z-стики стінки кожного модуля (Y на правій половині; ліва — дзеркальна)."""
    web = _sheet(project, project.spec.wing.materials.spar_web)
    prof = web_profile(project, wing)
    max_len = _max_len(project, web)
    out = {}
    for p in wing.panels:
        y0, y1 = pocket_range(project, wing, p.index)
        out[p.index] = _joint_positions(project, _panel_prof(prof, wing, p.index), max_len, y0, y1)
    return out


def module_region(project: Project, wing: WingGeometry, panel: int, side: float) -> Polygon:
    """Область стінки модуля в системі деталі (Y, Z). Межа біля стику — паралельна площині
    стику (слід бісектриси), на ``key_length`` вздовж панелі від лінії стику на хорді; при
    ``key_length`` = 0 — сама площина стику. ``side`` — +1 права половина, −1 ліва."""
    k = key_length(project, wing)
    p = wing.panels[panel]
    last = panel == len(wing.panels) - 1
    d = np.array([math.cos(p.gamma), math.sin(p.gamma)])
    ends = {st.y: st for st in wing.stations if st.kind in (StationKind.root, StationKind.brk)}

    def boundary(y: float, t: float, inward: float) -> tuple[np.ndarray, np.ndarray]:
        st = ends[min(ends, key=lambda yy: abs(yy - y))]
        e = np.array(st.e_n[1:3]) / np.linalg.norm(st.e_n[1:3])
        return web_point(wing, panel, t, 0.0)[1:] + d * k * inward, e

    big = 1e3
    a, ea = boundary(p.y0, 0.0, 1.0)
    if last:
        b, eb = web_point(wing, panel, 1.0, 0.0)[1:] + d * 50.0, np.array([-d[1], d[0]])
    else:
        b, eb = boundary(p.y1, 1.0, -1.0)
    pts = np.array([a - ea * big, b - eb * big, b + eb * big, a + ea * big]) * [side, 1.0]
    return Polygon(pts).buffer(0)


def web_tabs(project: Project, wing: WingGeometry) -> list[WebTab]:
    fs = project.settings.foam
    length = fs.spar_tab_length
    if length <= 0:
        return []
    sts = sorted(wing.stations, key=lambda s: s.y)
    margin = length / 2 + Z_STEP / 2 + 2.0  # від стику стінки
    clear = length / 2 + 5.0  # від нервюри
    # заборонені інтервали центру виступу: Z-стики модулів і кишені під ключ (стінки немає)
    forbidden = [
        (j - margin, j + margin) for js in module_joints(project, wing).values() for j in js
    ]
    edge = length / 2 + 2.0
    for p in wing.panels:
        y0, y1 = pocket_range(project, wing, p.index)
        forbidden += [(p.y0 - 1.0, y0 + edge), (y1 - edge, p.y1 + 1.0)]
    forbidden = [(a, b) for a, b in forbidden if b > a]
    cands: list[float] = []
    for a, b in zip(sts, sts[1:], strict=False):
        lo, hi = a.y + clear, b.y - clear
        if lo > hi:
            continue  # проліт закороткий — виступ зайшов би на нервюру
        mid = 0.5 * (a.y + b.y)
        # посередині прольоту; якщо там стик чи кишеня — найближче місце поруч
        options = [mid] + [y for f in forbidden for y in f]
        ok = [
            y
            for y in options
            if lo - 1e-9 <= y <= hi + 1e-9
            and all(not (f0 + 1e-9 < y < f1 - 1e-9) for f0, f1 in forbidden)
        ]
        if ok:
            cands.append(min(ok, key=lambda y: abs(y - mid)))
    chosen: list[float] = []
    for yc in cands:
        if not chosen or yc - chosen[-1] >= fs.spar_tab_pitch - 1e-6:
            chosen.append(yc)
    if (
        cands
        and chosen
        and fs.spar_tab_pitch > 0
        and cands[-1] - chosen[-1] >= 0.5 * fs.spar_tab_pitch
    ):
        chosen.append(cands[-1])  # законцівку теж охоплюємо
    out = []
    for yc in chosen:
        p = next(q for q in wing.panels if q.y0 - 1e-9 <= yc <= q.y1 + 1e-9)
        tc, dt = p.t_of_y(yc), 0.5 * length / p.length
        out.append(WebTab(p.index, tc - dt, tc + dt))
    return out


def tab_span(project: Project, wing: WingGeometry, tab: WebTab, lower: bool) -> tuple[float, float]:
    """(t0, t1) виступу стінки зверху чи знизу: нижній коротший на
    ``foam.spar_tab_lower_shorter`` з тим самим центром — низ стінки не сплутати з верхом."""
    if not lower:
        return tab.t0, tab.t1
    length = wing.panels[tab.panel].length
    full = (tab.t1 - tab.t0) * length
    new = max(full - project.settings.foam.spar_tab_lower_shorter, 0.4 * full)
    tc, dt = 0.5 * (tab.t0 + tab.t1), 0.5 * new / length
    return tc - dt, tc + dt


def _tab_polygons(project: Project, wing: WingGeometry) -> list[Polygon]:
    """Виступи стінки в системі деталі (Y, Z), обидві половини; з перекриттям 0.5 мм
    у тіло стінки, щоб злитися з ним."""
    skin = _sheet(project, project.spec.wing.materials.skin).thickness.measured
    out = []
    for tab in web_tabs(project, wing):
        for side in (0, 1):  # низ (коротший), верх
            pts = []
            for t in tab_span(project, wing, tab, lower=side == 0):
                w_out = surface_w(wing, tab.panel, t)[side]
                w_in = w_out + (skin + 0.5) * (1 if side == 0 else -1)
                pts.append((t, w_out, w_in))
            quad = [
                web_point(wing, tab.panel, pts[0][0], pts[0][1]),
                web_point(wing, tab.panel, pts[1][0], pts[1][1]),
                web_point(wing, tab.panel, pts[1][0], pts[1][2]),
                web_point(wing, tab.panel, pts[0][0], pts[0][2]),
            ]
            yz = np.array([[q[1], q[2]] for q in quad])
            for sign in (1.0, -1.0):
                out.append(Polygon(yz * [sign, 1.0]).buffer(0))
    return out


def build_spar_web_parts(project: Project, wing: WingGeometry) -> list[Part2D]:
    wm = project.spec.wing.materials
    web = _sheet(project, wm.spar_web)
    th = project.settings.parts.engrave_text_height
    prof = _mirror(web_profile(project, wing))
    ys = np.array([p[1] for p in prof])
    lo = np.array([p[2] for p in prof])
    mid = np.array([p[3] for p in prof])
    hi = np.array([p[4] for p in prof])
    y_lo = np.array([p[5] for p in prof])
    y_hi = np.array([p[6] for p in prof])
    # кінці стінки — на площинах кінцевих станцій: це зовнішні грані кінцевих нервюр (вони
    # стоять усередині обшивки), тож стінка входить у їхній проріз на всю товщину
    outline = Polygon(
        np.vstack([np.column_stack([y_hi, hi]), np.column_stack([y_lo[::-1], lo[::-1]])])
    ).buffer(0)
    full = outline  # без прорізів і виступів — з нього вирізаються ключі стику

    # «у замок»: прорізи зверху до середини на кожній нервюрі, уздовж нервюри (на вусі з V
    # нервюра нахилена на кут V — і проріз теж). Стінка стає першою в пази низу обшивки,
    # нервюри опускаються згори — у прорізи стінки й пази обшивки одночасно
    slots = []
    for st, y, _, z_mid, z_hi, _, yhi, en in prof:
        if in_pocket(project, wing, st):
            continue  # у кишені під ключ стінки немає
        rib_m = _sheet(project, wm.heavy_rib if st.heavy else wm.rib)
        double = st.kind in (StationKind.brk, StationKind.root)  # подвійні нервюри
        t = rib_m.thickness.measured * (2 if double else 1)
        cl = web.laser.fit_clearance
        e = np.array(en) / np.hypot(*en)
        perp = np.array([e[1], -e[0]])
        p_lo = np.array([yhi, z_hi]) + e * 1.0  # край прорізу — верх стінки (з запасом)
        p_mid = np.array([y, z_mid])
        if st.kind is StationKind.tip:
            # кінцева нервюра — усередині обшивки: центр прорізу на t/2 ближче до кореня
            out_dir = perp if perp[0] * y > 0 else -perp
            p_lo = p_lo - out_dir * t / 2
            p_mid = p_mid - out_dir * t / 2
        # торцеві нервюри на стику з V відсунуті від площини стику (joint_setback)
        sb = joint_setback(project, wing, st)
        half_lo = half_mid = 0.5 * (t + cl) + sb
        if st.kind is StationKind.brk:
            # дві нервюри зламу стоять у площинах своїх панелей (товщина кожної — уздовж її
            # e_s): у площині стінки, на висоті w від лінії зламу (уздовж бісектриси), вони
            # займають 2·t₁/cos δ − 2·σ·w·tan δ, δ = ΔΓ/2, σ — знак зміни V (для V угору
            # слід ширшає донизу). Проріз — трапеція за цим слідом + посадка
            delta = math.acos(max(-1.0, min(1.0, 1.0 / st.v_scale)))
            g_in = wing.panels[st.panel - 1].dihedral_deg
            g_out = wing.panels[st.panel].dihedral_deg
            sigma = 1.0 if g_out >= g_in else -1.0
            t1 = 0.5 * t + sb
            origin = np.array([math.copysign(abs(st.origin[1]), y), st.origin[2]])

            half_lo, half_mid = (
                t1 / math.cos(delta)
                - sigma * float(np.dot(pt - origin, e)) * math.tan(delta)
                + 0.5 * cl
                for pt in (p_lo, p_mid)
            )
        slots.append(
            Polygon(
                [
                    p_lo - perp * half_lo,
                    p_lo + perp * half_lo,
                    p_mid + perp * half_mid,
                    p_mid - perp * half_mid,
                ]
            )
        )
    outline = outline.difference(unary_union(slots))
    tabs = _tab_polygons(project, wing)
    if tabs:
        outline = outline.union(unary_union(tabs))
    # проріз кінцевої нервюри може збігтися з торцем стінки — без перемички нульової ширини
    outline = drop_slivers(outline)

    # модулі панелей: стінка між кишенями, Z-стики — усередині модуля
    joints_by_panel = module_joints(project, wing)
    d = Z_STEP / 2
    parts = []
    k_mark = 0
    for side, tag in ((1.0, "R"), (-1.0, "L")):
        for p in wing.panels:
            module = outline.intersection(module_region(project, wing, p.index, side))
            if module.is_empty:
                continue
            # ділимо в системі правої половини; ліва — дзеркально
            rest = affinity.scale(module, side, 1.0, origin=(0.0, 0.0))
            joints = joints_by_panel[p.index]
            pieces: list[Polygon] = []
            for yj in joints:
                zm = float(np.interp(yj, ys, mid))
                left_region = unary_union(
                    [box(-BIG, -BIG, yj - d, BIG), box(yj - d, -BIG, yj + d, zm)]
                )
                left = rest.intersection(left_region)
                rest = rest.difference(left_region)
                pieces.append(max(getattr(left, "geoms", [left]), key=lambda g: g.area))
            pieces.append(max(getattr(rest, "geoms", [rest]), key=lambda g: g.area))
            marks = []
            for yj in joints:
                k_mark += 1
                marks.append((side * yj, f"J{k_mark}"))
            base = f"W{p.index + 1}-WEB-{tag}"
            for n, piece in enumerate(pieces, start=1):
                poly = affinity.scale(piece, side, 1.0, origin=(0.0, 0.0))
                pid = base if len(pieces) == 1 else f"{base}{n}"
                engrave: list[np.ndarray] = []
                for yj, text in marks:
                    if poly.bounds[0] - Z_STEP <= yj <= poly.bounds[2] + Z_STEP:
                        zm = float(np.interp(yj, ys, mid))
                        right = 1.0 if poly.centroid.x > yj else -1.0
                        x0 = (
                            yj
                            + right * (d + 2.0)
                            - (0.0 if right > 0 else text_width(text, MARK_H))
                        )
                        strokes = [st + [x0, zm + 0.5] for st in text_strokes(text, MARK_H)]
                        if all(poly.buffer(-0.3).contains(LineString(st)) for st in strokes):
                            engrave += strokes
                # напис — уздовж панелі (на вусі з V стінка нахилена в системі деталі)
                ang = side * p.dihedral_deg
                flat = affinity.rotate(poly, -ang, origin=(0.0, 0.0))
                warnings: list[str] = []
                # IN — кінець до кореня, OUT — до законцівки (як на ключі зламу); оминаємо
                # мітки Z-стиків J<n> біля тих самих кінців
                avoid = [affinity.rotate(LineString(st), -ang, origin=(0.0, 0.0)) for st in engrave]
                ends = _end_marks(flat, th, unary_union(avoid) if avoid else None)
                if len(ends) < 2:
                    warnings.append(f"{pid}: мітки IN/OUT не вміщуються — не гравіюються")
                ends_flat = [q for m in ends for q in m]
                taken = flat
                if ends_flat:
                    taken = flat.difference(
                        unary_union([LineString(q) for q in ends_flat]).buffer(1.5)
                    )
                    taken = max(getattr(taken, "geoms", [taken]), key=lambda g: g.area)
                label = list(fit_label(pid, taken, th, prefer="center"))
                if not label:
                    warnings.append(f"{pid}: напис не вміщується — не гравіюється")
                texts = tuple(
                    np.asarray(affinity.rotate(LineString(q), ang, origin=(0.0, 0.0)).coords)
                    for q in (*ends_flat, *label)
                )
                parts.append(
                    Part2D(pid, web.id, poly, (*engrave, *texts), None, tuple(warnings), 1)
                )
    return parts + build_key_parts(project, wing, full)


END_ZONE = 40.0
"""Мітки IN/OUT стінки — у межах стількох мм від кінця модуля."""


def _end_marks(flat: Polygon, th: float, avoid: BaseGeometry | None) -> list[list[np.ndarray]]:
    """Мітки кінців шматка стінки в системі «уздовж панелі» (X — розмах): «IN» біля кінця
    ближче до кореня (менший |X|), «OUT» — біля дальнього. Порожньо — не вміщується."""
    minx, _, maxx, _ = flat.bounds
    zone = min(END_ZONE, (maxx - minx) / 3)
    root_left = abs(minx) < abs(maxx)
    left, right = box(minx, -BIG, minx + zone, BIG), box(maxx - zone, -BIG, maxx, BIG)
    out = []
    for text, z in (("IN", left if root_left else right), ("OUT", right if root_left else left)):
        area = flat.intersection(z)
        if avoid is not None:
            area = area.difference(avoid.buffer(1.0))
        geoms = [g for g in getattr(area, "geoms", [area]) if g.geom_type == "Polygon"]
        for g in sorted(geoms, key=lambda g: -g.area):
            strokes = list(fit_label(text, g, th, prefer="center"))
            if strokes:
                out.append(strokes)
                break
    return out


def key_id(st: RibStation) -> str:
    """Ключ стику: W-KEY0 — корінь, W-KEY<n> — злам перед панеллю n (з 1)."""
    return "W-KEY0" if st.kind is StationKind.root else f"W-KEY{st.panel + 1}"


def _arm_marks(
    wing: WingGeometry, st: RibStation, key: Polygon, pid: str, th: float, warnings: list[str]
) -> tuple[np.ndarray, ...]:
    """Мітки плечей ключа зламу: «IN» — плече в модуль ближче до кореня (з ID ключа), «OUT» —
    у крайній. Плечі ділить бісектриса стику; напис — уздовж плеча (під кутом V своєї
    панелі). Шари не дзеркальні: мітки одного шару лишаються під клеєм, другого — зовні."""
    j = np.array([st.origin[1], st.origin[2]])
    e = np.array([st.e_n[1], st.e_n[2]])
    e = e / np.hypot(*e)
    n = np.array([e[1], -e[0]])
    if n[0] > 0:
        n = -n  # до кореня (права половина: менший Y)
    inner_half = Polygon([j - e * BIG, j + e * BIG, j + e * BIG + n * BIG, j - e * BIG + n * BIG])
    arms = (
        (key.intersection(inner_half), wing.panels[st.panel - 1], (f"{pid} IN", "IN")),
        (key.difference(inner_half), wing.panels[st.panel], ("OUT",)),
    )
    out: list[np.ndarray] = []
    for arm, panel, texts in arms:
        arm = max(getattr(arm, "geoms", [arm]), key=lambda g: g.area)
        ang = panel.dihedral_deg
        flat = affinity.rotate(arm, -ang, origin=(0.0, 0.0))
        c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        rot = np.array([[c, -s_], [s_, c]])
        for text in texts:
            strokes = fit_label(text, flat, th, prefer="center")
            if strokes:
                out += [q @ rot.T for q in strokes]
                if text != texts[0]:
                    warnings.append(f"{pid}: ID не вміщується на плечі — лише «{text}»")
                break
        else:
            warnings.append(f"{pid}: мітка «{texts[-1]}» не вміщується — не гравіюється")
    return tuple(out)


def build_key_parts(project: Project, wing: WingGeometry, full: Polygon) -> list[Part2D]:
    """Ключі стику (modular-wing/02): пласкі деталі в площині стінки, що заходять у кишені
    обох модулів на ``foam.key_length`` і задають кут V стику. Гладкі (вставляються в уже
    закриті кишені): контур стінки між модулями мінус ``foam.key_clearance``. Кожен ключ —
    два шари, склеєні між собою (подвійна товщина): кореневий — 2 шт., ключ зламу — по два
    шари на кожну половину (4 шт.)."""
    fs = project.settings.foam
    if fs.key_length <= 0:
        return []
    web = _sheet(project, project.spec.wing.materials.spar_web)
    th = project.settings.parts.engrave_text_height
    out = []
    for st in wing.stations:
        if st.kind not in (StationKind.root, StationKind.brk):
            continue
        if st.kind is StationKind.root:
            around = [module_region(project, wing, 0, 1.0), module_region(project, wing, 0, -1.0)]
        else:
            around = [
                module_region(project, wing, st.panel - 1, 1.0),
                module_region(project, wing, st.panel, 1.0),
            ]
        j = np.array([st.origin[1], st.origin[2]])
        r = fs.key_length + 20.0
        region = box(j[0] - r, j[1] - r, j[0] + r, j[1] + r).difference(unary_union(around))
        piece = full.intersection(region)
        geoms = [g for g in getattr(piece, "geoms", [piece]) if g.geom_type == "Polygon"]
        if not geoms:
            continue
        key = max(geoms, key=lambda g: g.area).buffer(-fs.key_clearance, join_style="mitre")
        if key.is_empty:
            continue
        if not isinstance(key, Polygon):
            key = max(key.geoms, key=lambda g: g.area)
        pid = key_id(st)
        warnings: list[str] = []
        if st.kind is StationKind.brk:
            label = _arm_marks(wing, st, key, pid, th, warnings)
        else:
            label = fit_label(pid, key, th, prefer="center")
            if not label:
                warnings.append(f"{pid}: напис не вміщується — не гравіюється")
        n = 2 if st.kind is StationKind.root else 4  # шари × половини
        out.append(Part2D(pid, web.id, key, label, None, tuple(warnings), n))
    return out
