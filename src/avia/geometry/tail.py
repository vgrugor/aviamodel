"""Оперення з суцільного листа, рулі, кабанчики, серво й тяги.

- Стабілізатор задається в плані (x, y), кіль — у боковій проєкції (x, z від верху
  стабілізатора). Обидві поверхні — одна деталь на всю ширину/висоту.
- Шарніри прямі й перпендикулярні осі фюзеляжу (x = const): руль висоти — одна
  деталь, тож зламаний шарнір не дав би йому повертатися.
- Скіс передньої кромки руля — V-подібний, від середини товщини; ширина скосу
  ``(t/2)·tan δ`` дає відхилення δ без зіткнення (перевіряє ``hinge_clears``).
- Плече кабанчика: хід тяги ``r·sin θ_серво`` має дати кут руля δ →
  ``h = r·sin θ / sin δ``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box

from ..config import Project
from ..config.models import SheetMaterial, Surface
from .fuselage import FuselageGeometry

Vec = np.ndarray


def horn_arm(arm_radius: float, servo_throw_deg: float, surface_throw_deg: float) -> float:
    """Плече кабанчика (від осі шарніра до отвору), що дає потрібний кут руля."""
    travel = arm_radius * math.sin(math.radians(servo_throw_deg))
    return travel / math.sin(math.radians(surface_throw_deg))


def throw_for_arm(arm_radius: float, servo_throw_deg: float, arm: float) -> float:
    """Кут руля, який дає плече кабанчика ``arm`` (обернена до ``horn_arm``)."""
    travel = arm_radius * math.sin(math.radians(servo_throw_deg))
    return math.degrees(math.asin(min(1.0, travel / arm)))


def choose_horn_hole(
    holes: list[float],
    thickness: float,
    arm_radius: float,
    servo_throw_deg: float,
    target_deg: float,
) -> tuple[float, float, float]:
    """(отвір, плече від осі шарніра, кут руля) для покупного кабанчика.

    Плече = висота отвору над поверхнею + половина товщини (шарнір — на середині товщини).
    Береться найдовше плече, що ще дає не менше потрібного кута (точніше керування, а
    зайвий хід зріжуть кінцеві точки апаратури); якщо жоден не дає — найкоротше.
    """
    options = [(h, h + thickness / 2) for h in sorted(holes)]
    ok = [(h, a, throw_for_arm(arm_radius, servo_throw_deg, a)) for h, a in options]
    enough = [o for o in ok if o[2] >= target_deg - 1e-9]
    return max(enough, key=lambda o: o[1]) if enough else min(ok, key=lambda o: o[1])


def bevel_width(thickness: float, throw_deg: float) -> float:
    """Ширина V-скосу передньої кромки руля (по хорді) з кожного боку."""
    return 0.5 * thickness * math.tan(math.radians(throw_deg))


def hinge_clears(thickness: float, gap: float, bevel: float, throw_deg: float) -> bool:
    """Чи повертається руль на ±throw без перетину з нерухомою частиною.

    Вісь шарніра — посередині зазору на середині товщини (CA-петля).
    """
    t, g = thickness, gap
    fixed = box(-50, -t / 2, -g / 2, t / 2)
    moving = Polygon(
        [(g / 2 + bevel, t / 2), (g / 2, 0), (g / 2 + bevel, -t / 2), (50, -t / 2), (50, t / 2)]
    )
    for sign in (1, -1):
        rotated = affinity.rotate(moving, sign * throw_deg, origin=(0, 0))
        if rotated.intersection(fixed).area > 1e-6:
            return False
    return True


@dataclass(frozen=True, eq=False)
class ControlSurfaceGeom:
    name: str
    material: str
    thickness: float
    fixed: Polygon
    moving: Polygon
    hinge_x: float
    hinge_span: tuple[float, float]
    """Межі шарніра вздовж другої координати (y для стабілізатора, z для кіля)."""
    throw_deg: float
    bevel: float
    area_dm2: float
    horn_at: float
    """Положення кабанчика вздовж шарніра (y або z)."""
    horn_arm: float
    horn_base: float = 20.0
    """Довжина основи кабанчика вздовж хорди руля, мм (≤ налаштування, ≤ ширини руля)."""
    horn_hole: float | None = None
    """Покупний кабанчик: вибраний отвір (висота над поверхнею руля), мм."""
    horn_throw: float | None = None
    """Покупний кабанчик: кут руля, який дає вибраний отвір, градуси."""

    @property
    def controlled(self) -> bool:
        """Чи є руль (вільний політ — суцільна поверхня, ``moving`` порожній)."""
        return not self.moving.is_empty

    @property
    def outline(self) -> Polygon:
        """Уся поверхня: нерухома частина й руль."""
        return self.fixed if self.moving.is_empty else self.fixed.union(self.moving)


def fit_horn_base(cs: ControlSurfaceGeom, gap: float, wanted: float, min_web: float) -> float:
    """Найдовша основа кабанчика, що вміщується в руль біля кабанчика: від зазору й скосу
    до задньої кромки мінус перемичка. Вузький руль (мала модель) — коротша основа."""
    from shapely.geometry import LineString

    line = LineString([(-1e5, cs.horn_at), (1e5, cs.horn_at)])
    cut = cs.moving.intersection(line)
    if cut.is_empty:
        return wanted
    te = cut.bounds[2]
    start = cs.hinge_x + gap / 2 + cs.bevel + 2.0
    return max(6.0, min(wanted, te - min_web - start))


@dataclass(frozen=True)
class Pushrod:
    id: str
    material: str
    start: Vec
    end: Vec

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))


@dataclass(frozen=True, eq=False)
class TailGeometry:
    stab: ControlSurfaceGeom
    fin: ControlSurfaceGeom
    fin_tabs: tuple[tuple[float, float], ...]
    """Діапазони x шипів кіля (і пазів у стабілізаторі)."""
    stab_z_bottom: float
    """Z низу стабілізатора в системі моделі на шарнірі руля висоти."""
    servo_tray_x: tuple[float, float] | None
    """Межі рамки серво по x; ``None`` — без керування."""
    servo_tray_width: float
    pushrods: tuple[Pushrod, ...]
    warnings: tuple[str, ...] = ()

    @property
    def controlled(self) -> bool:
        return self.stab.controlled


def fin_tabs(x0: float, x1: float, length: float) -> tuple[tuple[float, float], ...]:
    """Шипи кіля на спільній хорді [x0, x1]: два по ``length`` з центрами на ¼ і ¾ — паз
    уздовж усієї хорди лишав половинки стабілізатора на двох вузьких перемичках біля кромок.
    Коротка спільна хорда (менше 3 × length) — один шип посередині."""
    span = x1 - x0
    if span < 3 * length:
        c, h = 0.5 * (x0 + x1), 0.5 * min(length, span)
        return ((c - h, c + h),)
    return tuple((c - length / 2, c + length / 2) for c in (x0 + 0.25 * span, x0 + 0.75 * span))


def _sheet(project: Project, mid: str) -> SheetMaterial:
    m = project.materials[mid]
    assert isinstance(m, SheetMaterial)
    return m


def _trapezoid(s: Surface, mirrored: bool) -> Polygon:
    """Обрис у власній системі (x, другa координата). Стабілізатор симетричний."""
    half = s.span / 2 if mirrored else s.span
    le_tip = s.x_le + half * math.tan(math.radians(s.sweep_deg))
    if mirrored:
        pts = [
            (le_tip, -half),
            (s.x_le, 0.0),
            (le_tip, half),
            (le_tip + s.tip_chord, half),
            (s.x_le + s.root_chord, 0.0),
            (le_tip + s.tip_chord, -half),
        ]
    else:
        pts = [
            (s.x_le, 0.0),
            (le_tip, half),
            (le_tip + s.tip_chord, half),
            (s.x_le + s.root_chord, 0.0),
        ]
    return Polygon(pts)


def _split(
    project: Project,
    name: str,
    s: Surface,
    material: SheetMaterial,
    mirrored: bool,
    fraction: float,
    throw: float,
) -> tuple[ControlSurfaceGeom, list[str]]:
    ts = project.settings.tail
    gap = ts.hinge_gap
    outline = _trapezoid(s, mirrored)
    hinge_x = s.x_le + (1 - fraction) * s.root_chord
    fixed = outline.intersection(box(-1e5, -1e5, hinge_x - gap / 2, 1e5))
    moving = outline.intersection(box(hinge_x + gap / 2, -1e5, 1e5, 1e5))
    _, lo, _, hi = moving.bounds
    warnings = []
    tip_le = s.x_le + (s.span / 2 if mirrored else s.span) * math.tan(math.radians(s.sweep_deg))
    tip_moving = tip_le + s.tip_chord - hinge_x
    if tip_moving < 10:
        warnings.append(f"{name}: на кінці руль вужчий за 10 мм ({tip_moving:.1f})")
    area = outline.area / 1e4
    t = material.thickness.measured
    rec = next(r.thickness for r in ts.thickness_by_area if area <= r.max_area)
    if t < rec - 1e-9:
        warnings.append(
            f"{name}: площа {area:.1f} дм² — рекомендовано лист ≥ {rec:g} мм, вибрано {t:g} мм"
        )
    bev = bevel_width(t, throw)
    if not hinge_clears(t, gap, bev, throw):
        warnings.append(f"{name}: скіс {bev:.2f} мм не дає відхилення {throw:g}°")
    arm = horn_arm(project.settings.servo.arm_radius, project.settings.servo.throw_deg, throw)
    geom = ControlSurfaceGeom(
        name, material.id, t, fixed, moving, hinge_x, (lo, hi), throw, bev, area, 0.0, arm
    )
    return geom, warnings


def _solid(
    project: Project, name: str, s: Surface, material: SheetMaterial, mirrored: bool
) -> tuple[ControlSurfaceGeom, list[str]]:
    """Суцільна поверхня без руля (вільний політ): ``moving`` порожній, «шарнір» — на ЗК."""
    outline = _trapezoid(s, mirrored)
    area = outline.area / 1e4
    t = material.thickness.measured
    rec = next(r.thickness for r in project.settings.tail.thickness_by_area if area <= r.max_area)
    warnings = []
    if t < rec - 1e-9:
        warnings.append(
            f"{name}: площа {area:.1f} дм² — рекомендовано лист ≥ {rec:g} мм, вибрано {t:g} мм"
        )
    te = outline.bounds[2]
    geom = ControlSurfaceGeom(
        name, material.id, t, outline, Polygon(), te, (0.0, 0.0), 0.0, 0.0, area, 0.0, 0.0
    )
    return geom, warnings


def _build_solid_tail(project: Project, fg: FuselageGeometry) -> TailGeometry:
    """Оперення вільнолітаючої моделі: суцільні стабілізатор і кіль, без серво й тяг."""
    spec = project.spec
    tm = spec.tail.materials
    mw = project.settings.parts.min_web
    stab, w1 = _solid(
        project, "стабілізатор", spec.tail.stabilizer, _sheet(project, tm.stabilizer), True
    )
    fin, w2 = _solid(project, "кіль", spec.tail.fin, _sheet(project, tm.fin), False)
    warnings = w1 + w2
    # шип кіля в паз стабілізатора — уздовж спільної хорди
    x0 = max(spec.tail.fin.x_le, spec.tail.stabilizer.x_le) + mw
    x1 = min(spec.tail.fin.x_le + spec.tail.fin.root_chord, stab.hinge_x) - mw
    if x1 - x0 < 10:
        warnings.append("шип кіля коротший за 10 мм — кіль погано тримається на стабілізаторі")
    z0 = float(fg.top(fg.stab_x0))
    # як у rc: Z низу стабілізатора на «шарнірі» (тут — на ЗК)
    z_stab_bottom = z0 - (stab.hinge_x - fg.stab_x0) * math.tan(math.radians(fg.stab_incidence_deg))
    return TailGeometry(
        stab=stab,
        fin=fin,
        fin_tabs=fin_tabs(x0, x1, project.settings.tail.fin_tab_length),
        stab_z_bottom=z_stab_bottom,
        servo_tray_x=None,
        servo_tray_width=0.0,
        pushrods=(),
        warnings=tuple(warnings),
    )


def build_tail(project: Project, fg: FuselageGeometry) -> TailGeometry:
    spec = project.spec
    if spec.free_flight:
        return _build_solid_tail(project, fg)
    ts = project.settings.tail
    tm = spec.tail.materials
    warnings: list[str] = []
    stab_m, fin_m = _sheet(project, tm.stabilizer), _sheet(project, tm.fin)
    stab, w1 = _split(
        project,
        "стабілізатор",
        spec.tail.stabilizer,
        stab_m,
        True,
        ts.elevator_chord_fraction,
        ts.elevator_throw_deg,
    )
    fin, w2 = _split(
        project, "кіль", spec.tail.fin, fin_m, False, ts.rudder_chord_fraction, ts.rudder_throw_deg
    )
    warnings += w1 + w2

    # руль напрямку не повинен зачіпати руль висоти, піднятий на максимальний кут
    tan_e = math.tan(math.radians(ts.elevator_throw_deg))
    sweep_zone = Polygon(
        [
            (stab.hinge_x - ts.hinge_gap, -1.0),
            (stab.hinge_x - ts.hinge_gap, 2.0),
            (stab.hinge_x + 1e3, 2.0 + 1e3 * tan_e),
            (stab.hinge_x + 1e3, -1.0),
        ]
    )
    fin_moving = fin.moving.difference(sweep_zone)
    if not isinstance(fin_moving, Polygon):
        fin_moving = max(getattr(fin_moving, "geoms", [fin_moving]), key=lambda g: g.area)
    # кабанчик руля напрямку — над зоною, яку замітає піднятий руль висоти:
    # задній край прорізу кабанчика має бути вище за цю зону на min_web
    mw = project.settings.parts.min_web
    # товщина кабанчика: вирізного — з матеріалу; покупного — типова пластикова 1.5 мм
    horn_t = _sheet(project, tm.horn).thickness.measured if tm.horn else 1.5
    rudder_base = min(
        ts.horn_base_length, fin.moving.bounds[2] - fin.hinge_x - mw - fin.bevel - 2.0
    )
    rudder_base = max(6.0, rudder_base)
    slot_end = fin.hinge_x + ts.hinge_gap / 2 + fin.bevel + 2.0 + rudder_base - 2.0
    zone_top = 2.0 + max(0.0, slot_end - (stab.hinge_x - ts.hinge_gap)) * tan_e
    rudder_horn_z = max(8.0, zone_top + mw + horn_t / 2 + 1.0)
    fin = ControlSurfaceGeom(**{**fin.__dict__, "moving": fin_moving, "horn_at": rudder_horn_z})
    fin = ControlSurfaceGeom(
        **{**fin.__dict__, "horn_base": fit_horn_base(fin, ts.hinge_gap, rudder_base, mw)}
    )

    # шип кіля в паз стабілізатора — лише в межах нерухомої частини обох
    x0 = max(spec.tail.fin.x_le, spec.tail.stabilizer.x_le) + mw
    x1 = min(fin.hinge_x, stab.hinge_x) - ts.hinge_gap / 2 - mw
    if x1 - x0 < 10:
        warnings.append("шип кіля коротший за 10 мм — кіль погано тримається на стабілізаторі")

    # кабанчик руля висоти — знизу, зміщений від центру, щоб не заважати руль напрямку
    horn_y = 0.5 * float(fg.width(fg.x_end)) + 6.0
    stab = ControlSurfaceGeom(**{**stab.__dict__, "horn_at": horn_y})
    stab = ControlSurfaceGeom(
        **{**stab.__dict__, "horn_base": fit_horn_base(stab, ts.hinge_gap, ts.horn_base_length, mw)}
    )

    # покупний кабанчик: отвір замість розрахованого плеча
    if spec.components.horn:
        holes = project.components[spec.components.horn].holes
        sv = project.settings.servo
        chosen = []
        for cs in (stab, fin):
            hole, arm, throw = choose_horn_hole(
                holes, cs.thickness, sv.arm_radius, sv.throw_deg, cs.throw_deg
            )
            if throw < cs.throw_deg - 0.5:
                warnings.append(
                    f"{cs.name}: найкоротший отвір кабанчика ({hole:g} мм) дає лише ±{throw:.0f}° "
                    f"замість ±{cs.throw_deg:g}° — візьміть довшу качалку серво"
                )
            chosen.append(
                ControlSurfaceGeom(
                    **{**cs.__dict__, "horn_arm": arm, "horn_hole": hole, "horn_throw": throw}
                )
            )
        stab, fin = chosen

    # Z стабілізатора на шарнірі руля висоти (площадка йде під кутом установки)
    z0 = float(fg.top(fg.stab_x0))
    z_stab_bottom = z0 - (stab.hinge_x - fg.stab_x0) * math.tan(math.radians(fg.stab_incidence_deg))
    z_stab_top = z_stab_bottom + stab.thickness

    # серво
    servo_zone = next(z for z in fg.zones if z.kind == "servo")
    comp = project.components[spec.components.servos[0]]
    sx = comp.size.x if comp.size else 23.0
    sy = comp.size.y if comp.size else 12.0
    sz = comp.size.z if comp.size else 22.0
    tray_len = sx + 16.0
    cx = 0.5 * (servo_zone.x0 + servo_zone.x1)
    tray_x = (cx - tray_len / 2, cx + tray_len / 2)
    if tray_len > servo_zone.x1 - servo_zone.x0:
        warnings.append("рамка серво довша за відсік серво")
    inner = min(float(fg.width(x)) - 2 * fg.wall(x) for x in np.linspace(tray_x[0], tray_x[1], 8))
    n_servo = len(spec.components.servos)
    if n_servo * (sy + project.settings.servo.cutout_clearance) + (n_servo + 1) * mw > inner:
        warnings.append(
            f"{n_servo} серво шириною {sy:g} мм не вміщуються в рамку шириною {inner:.1f} мм"
        )

    z_tray = 0.5 * (float(fg.bottom(cx)) + float(fg.top_edge(cx)))
    arm_z = z_tray + sz + 4.0
    pitch = sy + mw
    servo_y = [(i - (n_servo - 1) / 2) * pitch for i in range(n_servo)]
    elev_hole = np.array([stab.hinge_x, horn_y, z_stab_bottom - stab.horn_arm])
    rud_hole = np.array(
        [fin.hinge_x, -(fin.thickness / 2 + fin.horn_arm), z_stab_top + rudder_horn_z]
    )
    pushrods = (
        Pushrod("P-ELEV", tm.pushrod, np.array([cx, servo_y[-1], arm_z]), elev_hole),
        Pushrod("P-RUDDER", tm.pushrod, np.array([cx, servo_y[0], arm_z]), rud_hole),
    )
    stock = project.materials[tm.pushrod]
    for p in pushrods:
        if p.length > getattr(stock, "length", math.inf):
            warnings.append(f"{p.id}: тяга {p.length:.0f} мм довша за пруток {stock.id}")

    return TailGeometry(
        stab=stab,
        fin=fin,
        fin_tabs=fin_tabs(x0, x1, project.settings.tail.fin_tab_length),
        stab_z_bottom=z_stab_bottom,
        servo_tray_x=tray_x,
        servo_tray_width=inner,
        pushrods=pushrods,
        warnings=tuple(warnings),
    )
