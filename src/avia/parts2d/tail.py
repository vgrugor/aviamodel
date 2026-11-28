"""Деталі оперення: стабілізатор, руль висоти, кіль, руль напрямку, кабанчики, рамка серво.

Системи координат: стабілізатор і руль висоти — (x, y) у плані; кіль і руль
напрямку — (x, z) від верху стабілізатора; кабанчик — (a, b): a уздовж хорди від
початку основи, b — висота від поверхні руля; рамка серво — (x, y).

CA-петлі вставляються в прорізи на торцях, які лазер зробити не може: на обох
краях шарніра гравіюються мітки, де різати прорізи. Скіс передньої кромки руля
шліфується до гравійованої лінії.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from ..config import Project
from ..config.models import SheetMaterial
from ..geometry.tail import ControlSurfaceGeom, TailGeometry
from .label import fit_label
from .part import Part2D

TICK = 3.0
"""Довжина мітки під CA-петлю, мм."""


def _sheet(project: Project, mid: str) -> SheetMaterial:
    m = project.materials[mid]
    assert isinstance(m, SheetMaterial)
    return m


def _hinge_ticks(
    cs: ControlSurfaceGeom, pitch: float, x_edge: float, direction: float
) -> list[np.ndarray]:
    lo, hi = cs.hinge_span
    n = max(2, int((hi - lo) // pitch) + 1)
    out = []
    for v in np.linspace(lo + 0.5 * (hi - lo) / n, hi - 0.5 * (hi - lo) / n, n):
        out.append(np.array([[x_edge, v], [x_edge + direction * TICK, v]]))
    return out


def _inside(poly: Polygon, strokes: list[np.ndarray]) -> list[np.ndarray]:
    return [s for s in strokes if poly.buffer(1e-6).contains(LineString(s))]


def build_tail_parts(project: Project, tg: TailGeometry) -> list[Part2D]:
    tm = project.spec.tail.materials
    ts = project.settings.tail
    th = project.settings.parts.engrave_text_height
    # покупні кабанчик і рамка серво не вирізаються (задача foam 05/07)
    horn_m = _sheet(project, tm.horn) if tm.horn else None
    parts: list[Part2D] = []

    def surface_parts(cs: ControlSurfaceGeom, fixed_id: str, moving_id: str, extra_fixed) -> None:
        m = _sheet(project, cs.material)
        grain = None if m.grain == "none" else 90.0  # волокна вздовж шарніра (не жолобиться)
        gap = ts.hinge_gap
        fixed = cs.fixed
        if extra_fixed is not None:
            fixed = extra_fixed(fixed)
        if not cs.controlled:
            # вільний політ: суцільна поверхня без міток петель і скосу
            label = fit_label(fixed_id, fixed, th, prefer="center")
            parts.append(Part2D(fixed_id, m.id, fixed, label, grain))
            return
        warnings = []
        moving = cs.moving
        slot = box(0, 0, 0, 0)
        if horn_m is not None:
            # проріз під основу вирізного кабанчика в рулі (покупний — клеїться без прорізу)
            cl = m.laser.fit_clearance
            a0 = cs.hinge_x + gap / 2 + cs.bevel + 2.0
            a1 = a0 + cs.horn_base - 2.0  # шип кабанчика: від 2 до base-2
            w = horn_m.thickness.measured + cl
            slot = box(a0 + 2.0, cs.horn_at - w / 2, a1, cs.horn_at + w / 2)
            if not cs.moving.buffer(-project.settings.parts.min_web).contains(slot):
                warnings.append(f"{moving_id}: проріз під кабанчик виходить за край руля")
            moving = cs.moving.difference(slot)
        ticks_f = _inside(fixed, _hinge_ticks(cs, ts.hinge_pitch, cs.hinge_x - gap / 2, -1.0))
        ticks_m = _inside(moving, _hinge_ticks(cs, ts.hinge_pitch, cs.hinge_x + gap / 2, 1.0))
        lo, hi = cs.hinge_span
        bevel_line = np.array(
            [[cs.hinge_x + gap / 2 + cs.bevel, lo + 1], [cs.hinge_x + gap / 2 + cs.bevel, hi - 1]]
        )
        bevel_strokes = [s for s in [bevel_line] if moving.contains(LineString(s))] or [
            np.asarray(g.coords) for g in _clip_line(moving, bevel_line)
        ]
        parts.append(
            Part2D(
                fixed_id,
                m.id,
                fixed,
                tuple(ticks_f) + fit_label(fixed_id, fixed, th, prefer="front"),
                grain,
            )
        )
        parts.append(
            Part2D(
                moving_id,
                m.id,
                moving,
                tuple(ticks_m + bevel_strokes)
                + fit_label(moving_id, moving.difference(slot.buffer(1)), th),
                grain,
                tuple(warnings),
            )
        )

    fin_t = tg.fin.thickness
    stab_m = _sheet(project, tg.stab.material)
    x0, x1 = tg.fin_tab
    fin_slot_w = fin_t + stab_m.laser.fit_clearance

    surface_parts(
        tg.stab,
        "T-STAB",
        "T-ELEV",
        lambda p: p.difference(box(x0, -fin_slot_w / 2, x1, fin_slot_w / 2)),
    )
    stab_t = tg.stab.thickness
    surface_parts(
        tg.fin,
        "T-FIN",
        "T-RUDDER",
        lambda p: unary_union([p, box(x0, -stab_t, x1, 0.01)]),
    )

    if horn_m is not None and tg.controlled:
        for cs, pid in ((tg.stab, "T-HORN-E"), (tg.fin, "T-HORN-R")):
            parts.append(_horn(project, cs, pid, horn_m))
    if tm.servo_mount and tg.controlled:
        parts.append(_servo_tray(project, tg))
    return parts


def _clip_line(poly: Polygon, line: np.ndarray):
    inter = poly.intersection(LineString(line))
    return [
        g for g in getattr(inter, "geoms", [inter]) if isinstance(g, LineString) and g.length > 1
    ]


def _horn(project: Project, cs: ControlSurfaceGeom, pid: str, m: SheetMaterial) -> Part2D:
    ts = project.settings.tail
    gap = ts.hinge_gap
    base = cs.horn_base
    d = ts.horn_hole_diameter
    # шарнір — на a = -lead від початку основи; отвір над шарніром
    lead = gap / 2 + cs.bevel + 2.0
    h = cs.horn_arm
    r = d / 2 + 2.5
    hole_pts = [(-lead, h)]
    if h - 3 > r + 2:
        hole_pts.append((-lead, h - 3))  # запасний отвір: більший кут руля
    circle_pts = [c for p in hole_pts for c in Point(p).buffer(r, quad_segs=8).exterior.coords]
    hull = MultiPoint([(0.0, 0.0), (base, 0.0), *circle_pts]).convex_hull
    tab = box(2.0, -cs.thickness, base - 2.0, 0.01)
    outline = unary_union([hull, tab])
    for p in hole_pts:
        outline = outline.difference(Point(p).buffer(d / 2, quad_segs=12))
    grain = None if m.grain == "none" else 90.0
    label = fit_label(
        pid,
        outline.difference(box(-1e3, h - r - 1, 1e3, 1e3)),
        project.settings.parts.engrave_text_height,
    )
    return Part2D(pid, m.id, outline, label, grain)


def _servo_tray(project: Project, tg: TailGeometry) -> Part2D:
    spec = project.spec
    m = _sheet(project, spec.tail.materials.servo_mount)
    mw = project.settings.parts.min_web
    cl = project.settings.servo.cutout_clearance
    assert tg.servo_tray_x is not None
    x0, x1 = tg.servo_tray_x
    w = tg.servo_tray_width
    plate = box(0.0, -w / 2, x1 - x0, w / 2)
    cuts = []
    n = len(spec.components.servos)
    for i, sid in enumerate(spec.components.servos):
        comp = project.components[sid]
        sx = (comp.size.x if comp.size else 23.0) + cl
        sy = (comp.size.y if comp.size else 12.0) + cl
        pitch = sy + mw
        yc = (i - (n - 1) / 2) * pitch
        cx = 0.5 * (x1 - x0)
        cuts.append(box(cx - sx / 2, yc - sy / 2, cx + sx / 2, yc + sy / 2))
    outline = plate.difference(unary_union(cuts))
    label = fit_label("F-SERVO", outline, project.settings.parts.engrave_text_height)
    return Part2D("F-SERVO", m.id, outline, label, None if m.grain == "none" else 0.0)
