"""Стінка лонжерона крила foam_wrap (ADR-0008): XPS «у замок» з нервюрами, Z-стики.

Стінка стоїть на ``foam.spar_position`` хорди, між внутрішніми поверхнями обшивки, і
лежить у вертикальній площині вздовж розмаху. Злам V повертає крило саме в цій
площині, тож уся стінка від законцівки до законцівки — плоска «галочка» (зсув лінії
лонжерона по X через звуження — частки міліметра, ним нехтуємо).

Система деталі: (Y, Z) моделі (розмах і висота), стінка обох половин крила разом.
Верх і низ стінки — верх і низ тіла нервюри на лінії стінки на кожній станції,
лінійно між станціями: стінка точно збігається з нервюрами.

З'єднання з нервюрами «у замок»: нервюра має проріз зверху до середини, стінка —
знизу до середини (ширина = товщина нервюри + посадка; нервюри зламу й кореня подвійні).

Виступи (задача 11): зверху й знизу стінки до зовнішньої поверхні профілю, у наскрізні
пази обшивки; посередині кожного прольоту між нервюрами (``foam.spar_tab_pitch`` > 0 —
рідше), симетрично на обох половинах; якщо посередині стик стінки — поруч, поза стиком.

Стінка ріжеться на частини, що вміщуються в поле лазера. Стики — Z-подібні
(ступінь на середині висоти, довжина ``Z_STEP``), посередині прольоту між нервюрами і
не ближче ``foam.spar_joint_offset`` від стиків обшивки (корінь і злами).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from ..config import Project
from ..config.models import SheetMaterial
from ..geometry import RibStation, StationKind, WingGeometry
from ..nesting import usable_sheet
from .foam_ribs import foam_rib_body, web_slot_bounds
from .font import text_strokes, text_width
from .label import fit_label
from .part import Part2D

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


def _joint_positions(project: Project, prof, max_len: float) -> list[float]:  # noqa: ANN001
    """Жадібно: найдальший допустимий стик у межах max_len від початку частини."""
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
    start = ys[0]
    while arc(start, ys[-1]) > max_len:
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


def web_tabs(project: Project, wing: WingGeometry) -> list[WebTab]:
    fs = project.settings.foam
    length = fs.spar_tab_length
    if length <= 0:
        return []
    web = _sheet(project, project.spec.wing.materials.spar_web)
    joints = _joint_positions(project, _mirror(web_profile(project, wing)), _max_len(project, web))
    sts = sorted(wing.stations, key=lambda s: s.y)
    margin = length / 2 + Z_STEP / 2 + 2.0  # від стику стінки
    clear = length / 2 + 5.0  # від нервюри
    stops = sorted({abs(j) for j in joints})  # стики обох половин (вони несиметричні)
    cands: list[float] = []
    for a, b in zip(sts, sts[1:], strict=False):
        lo, hi = a.y + clear, b.y - clear
        if lo > hi:
            continue  # проліт закороткий — виступ зайшов би на нервюру
        mid = 0.5 * (a.y + b.y)
        # посередині прольоту; якщо там стик — найближче місце поруч, поза стиком
        options = [mid] + [j + d for j in stops for d in (-margin, margin)]
        ok = [
            y
            for y in options
            if lo - 1e-9 <= y <= hi + 1e-9 and all(abs(y - j) >= margin - 1e-9 for j in stops)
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


def _tab_polygons(project: Project, wing: WingGeometry) -> list[Polygon]:
    """Виступи стінки в системі деталі (Y, Z), обидві половини; з перекриттям 0.5 мм
    у тіло стінки, щоб злитися з ним."""
    skin = _sheet(project, project.spec.wing.materials.skin).thickness.measured
    out = []
    for tab in web_tabs(project, wing):
        for side in (0, 1):  # низ, верх
            pts = []
            for t in (tab.t0, tab.t1):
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

    # «у замок»: прорізи знизу до середини на кожній нервюрі, уздовж нервюри (на вусі з V
    # нервюра нахилена на кут V — і проріз теж)
    slots = []
    for st, y, z_lo, z_mid, _, ylo, _, en in prof:
        rib_m = _sheet(project, wm.heavy_rib if st.heavy else wm.rib)
        double = st.kind in (StationKind.brk, StationKind.root)  # подвійні нервюри
        t = rib_m.thickness.measured * (2 if double else 1)
        cl = web.laser.fit_clearance
        e = np.array(en) / np.hypot(*en)
        perp = np.array([e[1], -e[0]])
        p_lo = np.array([ylo, z_lo]) - e * 1.0
        p_mid = np.array([y, z_mid])
        if st.kind is StationKind.tip:
            # кінцева нервюра — усередині обшивки: центр прорізу на t/2 ближче до кореня
            out_dir = perp if perp[0] * y > 0 else -perp
            p_lo = p_lo - out_dir * t / 2
            p_mid = p_mid - out_dir * t / 2
        half_lo = half_mid = 0.5 * (t + cl)
        if st.kind is StationKind.brk:
            # дві нервюри зламу стоять у площинах своїх панелей (товщина кожної — уздовж її
            # e_s): у площині стінки, на висоті w від лінії зламу (уздовж бісектриси), вони
            # займають 2·t₁/cos δ − 2·σ·w·tan δ, δ = ΔΓ/2, σ — знак зміни V (для V угору
            # слід ширшає донизу). Проріз — трапеція за цим слідом + посадка
            delta = math.acos(max(-1.0, min(1.0, 1.0 / st.v_scale)))
            g_in = wing.panels[st.panel - 1].dihedral_deg
            g_out = wing.panels[st.panel].dihedral_deg
            sigma = 1.0 if g_out >= g_in else -1.0
            t1 = 0.5 * t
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

    # частини
    max_len = _max_len(project, web)
    joints = _joint_positions(project, prof, max_len)
    pieces: list[Polygon] = []
    rest = outline
    d = Z_STEP / 2
    for yj in joints:
        zm = float(np.interp(yj, ys, mid))
        left_region = unary_union([box(-BIG, -BIG, yj - d, BIG), box(yj - d, -BIG, yj + d, zm)])
        left = rest.intersection(left_region)
        rest = rest.difference(left_region)
        pieces.append(max(getattr(left, "geoms", [left]), key=lambda g: g.area))
    pieces.append(max(getattr(rest, "geoms", [rest]), key=lambda g: g.area))

    parts = []
    for n, poly in enumerate(pieces, start=1):
        pid = f"W-WEB{n}"
        engrave: list[np.ndarray] = []
        for k, yj in enumerate(joints, start=1):
            if poly.bounds[0] - Z_STEP <= yj <= poly.bounds[2] + Z_STEP:
                text = f"J{k}"
                zm = float(np.interp(yj, ys, mid))
                side = 1.0 if poly.centroid.x > yj else -1.0
                x0 = yj + side * (d + 2.0) - (0.0 if side > 0 else text_width(text, MARK_H))
                strokes = [s + [x0, zm + 0.5] for s in text_strokes(text, MARK_H)]
                if all(poly.buffer(-0.3).contains(LineString(s)) for s in strokes):
                    engrave += strokes
        label = fit_label(pid, poly, th, prefer="center")
        warnings = () if label else (f"{pid}: напис не вміщується — не гравіюється",)
        parts.append(Part2D(pid, web.id, poly, (*engrave, *label), None, warnings, 1))
    return parts
