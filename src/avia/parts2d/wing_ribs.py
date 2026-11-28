"""Нервюри крила як плоскі деталі з пазами, ніжками й написами.

Координати деталі — фізичні координати в площині нервюри: u уздовж незакрученої
хорди (X моделі) від ПК, w уздовж осі ``e_n`` станції. Профіль закручено навколо ЗК
і розтягнуто на ``v_scale`` (бісекторні нервюри), як і в ``RibStation.to_3d``.

Що робиться з профілем:
- у зоні D-box (від ПК до задньої грані лонжерона) контур зменшено на товщину обшивки;
- спереду профіль зрізано під рейку ПК, ззаду — під рейку ЗК;
- пази під полиці лонжерона стоять там, де вісь полиці (з ``geometry``) перетинає
  площину нервюри, тож паз і рейка збігаються за побудовою;
- нервюри на стиках з накладками V розрізано на передню (A) і задню (B) частини:
  накладки проходять крізь станцію з обох боків лонжерона;
- стапельні ніжки доходять до спільної площини стапеля панелі, з перешийком для
  відламування.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from ..config import Project
from ..config.models import SheetMaterial, StripMaterial, WingConstruction
from ..geometry import PanelGeom, RibStation, StationKind, StripMember, StripRole, WingGeometry
from .label import fit_label
from .part import Part2D

BIG = 1e4
NECK_HEIGHT = 1.5
"""Висота перешийка ніжки, мм."""
NOTCH_OVERLAP = 1.5
"""Наскільки перешийок заходить у тіло нервюри, мм."""
_E_X = np.array([1.0, 0.0, 0.0])


@dataclass(frozen=True)
class _Ctx:
    project: Project
    wing: WingGeometry
    sheeting_t: float
    cap: StripMaterial
    le_w: float
    te_w: float
    brace_t: float
    board: dict[int, float]
    """Відступ площини стапеля від опорної площини панелі (уздовж e_n панелі)."""


# --------------------------------------------------------------------- API


def build_rib_parts(project: Project, wing: WingGeometry) -> list[Part2D]:
    if wing.construction is WingConstruction.foam_wrap:
        from .foam_ribs import build_foam_rib_parts

        return build_foam_rib_parts(project, wing)
    wm = project.spec.wing.materials
    mats = project.materials
    sheet = mats[wm.sheeting]
    cap = mats[wm.spar_cap]
    le = mats[wm.leading_edge]
    te = mats[wm.trailing_edge]
    brace = mats[wm.dihedral_brace]
    assert isinstance(sheet, SheetMaterial) and isinstance(brace, SheetMaterial)
    assert isinstance(cap, StripMaterial)
    assert isinstance(le, StripMaterial) and isinstance(te, StripMaterial)

    ctx = _Ctx(
        project,
        wing,
        sheet.thickness.measured,
        cap,
        le.section.width,
        te.section.width,
        brace.thickness.measured,
        {},
    )
    bodies = {st.id: _body(ctx, st) for st in wing.stations}
    board = _boards(ctx, bodies)
    ctx = _Ctx(**{**ctx.__dict__, "board": board})
    parts: list[Part2D] = []
    for st in wing.stations:
        parts += _finish(ctx, st, bodies[st.id])
    return parts


def thin_web_warnings(part: Part2D, min_web: float) -> list[str]:
    """Ділянки, вужчі за ``min_web``: морфологічне відкриття контуру кругом діаметра
    ``min_web``. Тонке місце або розриває деталь на частини, або зникає як помітна
    смужка (опуклі кути дають лише крихти площею ≈ 0.2·min_web²)."""
    poly = part.outline
    probe = 0.98 * min_web  # перемичка рівно min_web — допустима
    opened = poly.buffer(-probe / 2, quad_segs=16).buffer(probe / 2, quad_segs=16)
    out = []
    if len(_polys(opened)) > len(_polys(poly)):
        c = _thinnest_point(poly, opened)
        out.append(
            f"{part.id}: перемичка тонша за {min_web:g} мм розділяє деталь "
            f"(біля u={c[0]:.1f}, w={c[1]:.1f})"
        )
    for g in _polys(poly.difference(opened)):
        if g.area > 0.5 * min_web**2 and g.minimum_rotated_rectangle.length > 2 * min_web:
            pt = g.representative_point()
            msg = f"{part.id}: перемичка тонша за {min_web:g} мм біля u={pt.x:.1f}, w={pt.y:.1f}"
            if not any(f"u={pt.x:.1f}" in m for m in out):
                out.append(msg)
    return out


def _thinnest_point(poly: Polygon, opened: BaseGeometry) -> tuple[float, float]:
    diff = poly.difference(opened)
    parts = _polys(diff)
    if not parts:
        return (0.0, 0.0)
    # місце розриву — частина різниці, що торкається двох шматків відкриття
    pieces = _polys(opened)
    for g in sorted(parts, key=lambda x: x.area):
        if sum(1 for q in pieces if g.buffer(0.01).intersects(q)) >= 2:
            pt = g.representative_point()
            return (pt.x, pt.y)
    pt = max(parts, key=lambda x: x.area).representative_point()
    return (pt.x, pt.y)


# ------------------------------------------------------------------ контур


def _body(ctx: _Ctx, st: RibStation) -> BaseGeometry:
    """Нервюра без ніжок: профіль, обшивка, зрізи під ПК/ЗК, пази полиць, розріз A/B."""
    c = st.chord
    spar_u0 = ctx.wing.spar_position * c
    cap_w = ctx.cap.section.width
    spar_back = spar_u0 + cap_w / 2

    base = Polygon(st.airfoil.loop() * c).buffer(0)
    inset = base.buffer(-ctx.sheeting_t, join_style="mitre")
    body = unary_union(
        [
            base.intersection(box(spar_back, -BIG, BIG, BIG)),
            inset.intersection(box(-BIG, -BIG, spar_back, BIG)),
        ]
    )
    body = body.intersection(box(ctx.le_w, -BIG, c - ctx.te_w, BIG))
    body = affinity.rotate(body, -st.twist_deg, origin=(c, 0.0))
    body = affinity.scale(body, 1.0, st.v_scale, origin=(0.0, 0.0))

    clearance = _rib_material(ctx, st).laser.fit_clearance
    notch_w = cap_w + clearance
    cap_h = ctx.cap.section.height * st.v_scale
    for (u, w), upper in _cap_centers(ctx, st):
        if upper:
            notch = box(u - notch_w / 2, w - cap_h / 2, u + notch_w / 2, BIG)
        else:
            notch = box(u - notch_w / 2, -BIG, u + notch_w / 2, w + cap_h / 2)
        body = body.difference(notch)

    if _has_brace(ctx, st):
        (u, _), _ = _cap_centers(ctx, st)[0]
        half = cap_w / 2 + ctx.brace_t + clearance
        body = body.difference(box(u - half, -BIG, u + half, BIG))
    return body


def _rib_material(ctx: _Ctx, st: RibStation) -> SheetMaterial:
    wm = ctx.project.spec.wing.materials
    m = ctx.project.materials[wm.heavy_rib if st.heavy else wm.rib]
    assert isinstance(m, SheetMaterial)
    return m


def _members_for(ctx: _Ctx, st: RibStation) -> list[StripMember]:
    panel = st.panel - 1 if st.kind is StationKind.brk else st.panel
    return [
        m
        for m in ctx.wing.members
        if m.panel == panel and m.role in (StripRole.spar_cap_top, StripRole.spar_cap_bottom)
    ]


def _cap_centers(ctx: _Ctx, st: RibStation) -> list[tuple[tuple[float, float], bool]]:
    """Перетин осей полиць з площиною нервюри → (u, w) і чи верхня."""
    normal = np.cross(_E_X, st.e_n)
    out = []
    for m in _members_for(ctx, st):
        d = m.end - m.start
        t = float(np.dot(normal, st.origin - m.start) / np.dot(normal, d))
        p = m.start + t * d - st.origin
        out.append(((float(p @ _E_X), float(p @ st.e_n)), m.role is StripRole.spar_cap_top))
    return sorted(out, key=lambda x: not x[1])  # верхня першою


def _has_brace(ctx: _Ctx, st: RibStation) -> bool:
    return any(abs(b.y - st.y) < 1e-6 for b in ctx.wing.braces) and st.kind in (
        StationKind.root,
        StationKind.brk,
    )


# ------------------------------------------------------------------ стапель


def _board_panel(st: RibStation) -> int:
    """Нервюра зламу стоїть на стапелі внутрішньої панелі (її збирають першою)."""
    return st.panel - 1 if st.kind is StationKind.brk else st.panel


def _panel_dist(panel: PanelGeom, st: RibStation, uw: np.ndarray) -> np.ndarray:
    o = panel.le_point(0.0)
    pts = st.origin + uw[:, :1] * _E_X + uw[:, 1:2] * st.e_n
    return (pts - o) @ panel.e_n


def _boards(ctx: _Ctx, bodies: dict[str, BaseGeometry]) -> dict[int, float]:
    gap = ctx.project.settings.parts.jig_clearance
    lowest: dict[int, float] = {}
    for st in ctx.wing.stations:
        p = ctx.wing.panels[_board_panel(st)]
        pts = np.vstack([np.asarray(g.exterior.coords) for g in _polys(bodies[st.id])])
        d = float(_panel_dist(p, st, pts).min())
        lowest[p.index] = min(lowest.get(p.index, math.inf), d)
    return {k: v - gap for k, v in lowest.items()}


def _tab(ctx: _Ctx, st: RibStation, body: BaseGeometry, u: float) -> BaseGeometry | None:
    s = ctx.project.settings.parts
    tw, nw = s.jig_tab_width, s.jig_tab_width * s.jig_tab_neck
    strip = body.intersection(box(u - tw / 2, -BIG, u + tw / 2, BIG))
    if strip.is_empty:
        return None
    w_bot = strip.bounds[1]
    # перешийок має впиратися в тіло по всій ширині
    neck_strip = body.intersection(box(u - nw / 2, -BIG, u + nw / 2, BIG))
    if neck_strip.is_empty:
        return None
    w_neck_top = neck_strip.bounds[1] + NOTCH_OVERLAP

    panel = ctx.wing.panels[_board_panel(st)]
    o = panel.le_point(0.0)
    w_end = (ctx.board[panel.index] - float((st.origin - o) @ panel.e_n)) / float(
        st.e_n @ panel.e_n
    )
    if w_end >= w_bot - NECK_HEIGHT:
        return None
    leg = box(u - tw / 2, w_end, u + tw / 2, w_bot - NECK_HEIGHT)
    neck = box(u - nw / 2, w_bot - NECK_HEIGHT - 0.01, u + nw / 2, w_neck_top)
    return unary_union([leg, neck])


def _tab_positions(ctx: _Ctx, st: RibStation, piece: Polygon) -> list[float]:
    s = ctx.project.settings.parts
    tw = s.jig_tab_width
    c = st.chord
    (u_cap, _), _ = _cap_centers(ctx, st)[0]
    cap_front = u_cap - ctx.cap.section.width / 2
    cap_back = u_cap + ctx.cap.section.width / 2
    if _has_brace(ctx, st):
        cap_back += ctx.brace_t
    candidates = [
        0.5 * (ctx.le_w + cap_front),  # у D-box
        cap_back + s.min_web + tw / 2 + 2.0,  # одразу за лонжероном
        c - ctx.te_w - s.min_web - tw / 2 - 2.0,  # перед ЗК
    ]
    minx, _, maxx, _ = piece.bounds
    inside = [u for u in candidates if minx + tw / 2 + 1 < u < maxx - tw / 2 - 1]
    if len(inside) == 3:
        inside = [inside[0], inside[2]]  # ціла нервюра: спереду й ззаду
    return inside


# ------------------------------------------------------------------ збирання


def _finish(ctx: _Ctx, st: RibStation, body: BaseGeometry) -> list[Part2D]:
    pieces = sorted(_polys(body), key=lambda g: g.bounds[0])
    suffixes = [""] if len(pieces) == 1 else [chr(ord("A") + i) for i in range(len(pieces))]
    mat = _rib_material(ctx, st)
    s = ctx.project.settings.parts
    out = []
    for piece, suffix in zip(pieces, suffixes, strict=True):
        pid = st.id + suffix
        warnings: list[str] = []
        holes = _lightening_holes(ctx, st, piece) if s.lightening_holes else None
        solid = piece if holes is None or holes.is_empty else piece.difference(holes)
        tabs = [t for u in _tab_positions(ctx, st, piece) if (t := _tab(ctx, st, piece, u))]
        if not tabs:
            warnings.append(f"{pid}: не вдалося поставити стапельну ніжку")
        outline = unary_union([solid, *tabs])
        if not isinstance(outline, Polygon):
            outline = max(_polys(outline), key=lambda g: g.area)
            warnings.append(f"{pid}: контур розпався, залишено найбільшу частину")
        label = fit_label(pid, piece, s.engrave_text_height)
        if not label:
            warnings.append(f"{pid}: напис не вміщується — не гравіюється")
        grain = None if mat.grain == "none" else 0.0
        part = Part2D(pid, mat.id, outline, label, grain, (), st.quantity)
        warnings += thin_web_warnings(Part2D(pid, mat.id, solid), s.min_web)
        out.append(Part2D(pid, mat.id, outline, label, grain, tuple(warnings), part.quantity))
    return out


def _lightening_holes(ctx: _Ctx, st: RibStation, piece: Polygon) -> BaseGeometry | None:
    mw = 1.05 * ctx.project.settings.parts.min_web  # із запасом над мінімумом
    centers = _cap_centers(ctx, st)
    u_from = centers[0][0][0] + ctx.cap.section.width / 2 + 2 * mw
    u_to = piece.bounds[2] - 2 * mw
    if u_to - u_from < 4 * mw:
        return None
    region = piece.buffer(-mw).intersection(box(u_from, -BIG, u_to, BIG))
    if region.is_empty:
        return None
    _, miny, _, maxy = region.bounds
    h = maxy - miny
    n = max(1, round((u_to - u_from) / (2.5 * max(h, mw))))
    band = (u_to - u_from - (n - 1) * mw) / n
    holes = []
    r = min(3.0, 0.3 * h)
    for i in range(n):
        a = u_from + i * (band + mw)
        hole = region.intersection(box(a, -BIG, a + band, BIG)).buffer(-r).buffer(r)
        if hole.area > 20.0:
            holes.append(hole)
    return unary_union(holes) if holes else None


def _polys(g: BaseGeometry) -> list[Polygon]:
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)]
