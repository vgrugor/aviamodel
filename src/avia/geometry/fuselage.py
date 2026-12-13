"""Коробчастий фюзеляж: обриси, ложемент крила, площадка стабілізатора, шпангоути, зони.

Система фюзеляжу збігається з системою моделі: X назад від ПК кореня крила, Z вгору,
вісь фюзеляжу — Z = 0. Крило стоїть під кутом установки ``wing_incidence_deg``
(додатний — ніс угору) з ПК кореня на верхньому краї борту при X = 0.

Борт лежить у вертикальній площині, що повертається в плані разом із шириною
(одинарна кривизна навколо вертикалі); розгортка борту — координата ``s(x)``,
довжина вздовж його серединної лінії в плані.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from ..airfoil import Airfoil
from ..config import Project
from ..config.models import SheetMaterial

Array = NDArray[np.float64]
_GRID = 2000
DOWEL_MARGIN = 10.0
"""Запас дублера за задньою паличкою, мм."""


class FormerKind(StrEnum):
    nose = "nose"
    ballast = "ballast"
    servo = "servo"
    wing_le = "wing_le"
    wing_te = "wing_te"
    fill = "fill"
    tail = "tail"


@dataclass(frozen=True)
class Former:
    id: str
    kind: FormerKind
    x: float
    inner_width: float
    """Між внутрішніми гранями (борт + дублер)."""
    wall: float
    """Товщина стінки з кожного боку: борт + дублер (довжина шипа)."""
    z_bottom: float
    """Низ шпангоута (на днищі)."""
    z_top: float
    """Верх шпангоута (під палубою/люком або на ложементі)."""


@dataclass(frozen=True)
class Zone:
    kind: str
    """ballast, battery, servo, receiver."""
    x0: float
    x1: float


@dataclass(frozen=True, eq=False)
class FuselageGeometry:
    x_nose: float
    x_end: float
    wing_chord: float
    wing_incidence_deg: float
    stab_x0: float
    stab_x1: float
    stab_incidence_deg: float
    doubler_x_end: float
    side_t: float
    doubler_t: float
    bottom_t: float
    deck_t: float
    formers: tuple[Former, ...]
    zones: tuple[Zone, ...]
    dowels: tuple[tuple[float, float], ...]
    """(x, z) центрів штирів під гумки."""
    _x: Array
    _top: Array
    _top_edge: Array
    _bottom: Array
    _width: Array
    _s: Array
    _s_top: Array
    _s_bottom: Array
    warnings: tuple[str, ...] = ()

    # ------------------------------------------------------------ функції X

    def top(self, x: Array | float) -> Array:
        """Верх борту за профілем (без ложемента й площадки)."""
        return np.interp(x, self._x, self._top)

    def top_edge(self, x: Array | float) -> Array:
        """Фактичний верхній край борту: з ложементом крила й площадкою стабілізатора."""
        return np.interp(x, self._x, self._top_edge)

    def bottom(self, x: Array | float) -> Array:
        return np.interp(x, self._x, self._bottom)

    def width(self, x: Array | float) -> Array:
        return np.interp(x, self._x, self._width)

    def s(self, x: Array | float) -> Array:
        """Розгортка борту: довжина вздовж серединної лінії борту в плані."""
        return np.interp(x, self._x, self._s)

    def s_top(self, x: Array | float) -> Array:
        """Розгортка палуби/люка вздовж верхнього краю (по нахилу)."""
        return np.interp(x, self._x, self._s_top)

    def s_bottom(self, x: Array | float) -> Array:
        return np.interp(x, self._x, self._s_bottom)

    def x_of_s(self, s: Array | float) -> Array:
        """Обернена до ``s``: де по X лежить точка розгортки борту."""
        return np.interp(s, self._s, self._x)

    def x_of_s_top(self, s: Array | float) -> Array:
        return np.interp(s, self._s_top, self._x)

    def x_of_s_bottom(self, s: Array | float) -> Array:
        return np.interp(s, self._s_bottom, self._x)

    def wall(self, x: float) -> float:
        return self.side_t + (self.doubler_t if x <= self.doubler_x_end + 1e-9 else 0.0)

    @property
    def grid(self) -> Array:
        return self._x


def saddle_curve(airfoil: Airfoil, chord: float, incidence_deg: float, z_le: float) -> Array:
    """Нижній контур кореневого профілю під кутом установки: точки (x, z) від ПК до ЗК."""
    pts = np.column_stack([airfoil.x * chord, airfoil.lower * chord])
    a = math.radians(incidence_deg)
    # ніс угору: ЗК опускається
    x = pts[:, 0] * math.cos(a) + pts[:, 1] * math.sin(a)
    z = -pts[:, 0] * math.sin(a) + pts[:, 1] * math.cos(a) + z_le
    return np.column_stack([x, z])


def _sheet(project: Project, mid: str) -> SheetMaterial:
    m = project.materials[mid]
    assert isinstance(m, SheetMaterial)
    return m


def _arclength(x: Array, y: Array) -> Array:
    seg = np.hypot(np.diff(x), np.diff(y))
    return x[0] + np.concatenate([[0.0], np.cumsum(seg)])


def _rc_zones(
    stations: list[tuple[FormerKind, float]],
    xs: list[float],
    x_servo: float,
    chord: float,
    former_t: float,
    warnings: list[str],
) -> tuple[Zone, ...]:
    """Відсіки радіокерованої моделі: баласт, акумулятор, серво, приймач."""
    # межа акумулятора й серво: шпангоут серво, а якщо ніс закороткий для нього —
    # серво займають останні servo_bay_length мм перед крилом (але не далі шпангоута баласту)
    has_servo_former = any(k is FormerKind.servo for k, _ in stations)
    # без шпангоута серво акумулятор і серво ділять один відсік аж до ПК крила
    battery_x1 = x_servo if has_servo_former else 0.0
    servo_x0 = x_servo if has_servo_former else max(x_servo, xs[1] + former_t)
    if not has_servo_former:
        warnings.append(
            "ніс закороткий для окремого шпангоута серво: серво й акумулятор в одному "
            "відсіку перед крилом"
        )
    return (
        Zone("ballast", xs[0] + former_t / 2, xs[1] - former_t / 2),
        Zone("battery", xs[1] + former_t / 2, battery_x1 - former_t / 2),
        Zone("servo", servo_x0 + former_t / 2, -former_t / 2),
        Zone("receiver", former_t / 2, chord - former_t / 2),
    )


def build_fuselage(
    project: Project,
    root_airfoil: Airfoil,
    wing_incidence_deg: float = 0.0,
    stab_incidence_deg: float = 0.0,
) -> FuselageGeometry:
    spec = project.spec
    f = spec.fuselage
    fs = project.settings.fuselage
    fm = f.materials
    side_t = _sheet(project, fm.side).thickness.measured
    doubler_t = _sheet(project, fm.doubler).thickness.measured
    bottom_t = _sheet(project, fm.bottom).thickness.measured
    deck_t = _sheet(project, fm.deck).thickness.measured
    former_t = _sheet(project, fm.former).thickness.measured
    chord = spec.wing.root_chord
    warnings: list[str] = []

    x_nose, x_end = f.side[0].x, f.side[-1].x
    x = np.linspace(x_nose, x_end, _GRID)
    # точки злому профілю й плану мають бути у сітці точно
    x = np.unique(np.concatenate([x, [p.x for p in f.side], [p.x for p in f.plan]]))
    top = np.interp(x, [p.x for p in f.side], [p.top for p in f.side])
    bottom = np.interp(x, [p.x for p in f.side], [p.bottom for p in f.side])
    width = np.interp(x, [p.x for p in f.plan], [p.width for p in f.plan])

    # ложемент крила
    z_le = float(np.interp(0.0, x, top))
    sad = saddle_curve(root_airfoil, chord, wing_incidence_deg, z_le)
    order = np.argsort(sad[:, 0])
    sx, sz = sad[order, 0], sad[order, 1]
    top_edge = top.copy()
    in_wing = (x >= sx[0]) & (x <= sx[-1])
    top_edge[in_wing] = np.interp(x[in_wing], sx, sz)
    # під крилом верхній край борту замінюється ложементом (і піднімається до нього,
    # якщо нижня поверхня профілю вгнута) — крило лягає на борт по всій хорді
    if x_end < chord:
        warnings.append("фюзеляж закінчується раніше за ЗК крила")

    # площадка стабілізатора
    stab = spec.tail.stabilizer
    stab_x0 = stab.x_le
    hinge_x = stab.x_le + (1 - project.settings.tail.elevator_chord_fraction) * stab.root_chord
    # площадка — від ПК стабілізатора до кінця фюзеляжу або ЗК стабілізатора
    stab_x1 = min(stab.x_le + stab.root_chord, x_end)
    if stab_x0 >= x_end:
        warnings.append(
            f"стабілізатор (x={stab_x0:g}) починається за кінцем фюзеляжу (x={x_end:g})"
        )
        stab_x1 = stab_x0
    elif x_end > hinge_x + 1e-9 and not spec.free_flight:  # без руля фюзеляж може йти до ЗК
        warnings.append(
            f"фюзеляж (до x={x_end:g}) заходить під руль висоти (шарнір x={hinge_x:.0f}) — "
            "руль не відхилиться вниз; вкоротіть фюзеляж або посуньте стабілізатор"
        )
    # за крилом верх борту йде прямою від висоти ЗК крила до площадки стабілізатора (не вище
    # за профіль): крило з великим кутом установки опускає ЗК нижче лінії верху, і без цього
    # за ЗК лишалася б сходинка, а над задньою частиною крила — «провал»
    z_te = float(sz[-1])
    if stab_x0 > sx[-1] + 1e-9:
        aft = (x > sx[-1]) & (x < stab_x0)
        z_st = float(np.interp(stab_x0, x, top))
        line = z_te + (x[aft] - sx[-1]) * (z_st - z_te) / (stab_x0 - sx[-1])
        top_edge[aft] = np.minimum(top[aft], line)

    in_stab = (x >= stab_x0) & (x <= stab_x1)
    z0 = float(np.interp(stab_x0, x, top))
    top_edge[in_stab] = z0 - (x[in_stab] - stab_x0) * math.tan(math.radians(stab_incidence_deg))

    y_mid = 0.5 * width - 0.5 * side_t
    s = _arclength(x, y_mid)
    s_top = _arclength(x, top_edge)
    s_bottom = _arclength(x, bottom)

    min_web = project.settings.parts.min_web
    # дублери від носа до ЗК крила; паз шпангоута ЗК має мати перемичку до краю дублера
    doubler_end = chord + former_t / 2 + 2 * min_web
    # дублер охоплює й задню паличку під гумки (з запасом за отвором): борт XPS 3 мм сам
    # не тримає паличку — зминається й виривається до верхнього краю
    doubler_end = max(doubler_end, chord + fs.dowel_offset + fs.dowel_diameter / 2 + DOWEL_MARGIN)

    def wall(xx: float) -> float:
        return side_t + (doubler_t if xx <= doubler_end + 1e-9 else 0.0)

    def inner_w(xx: float) -> float:
        return float(np.interp(xx, x, width)) - 2 * wall(xx)

    # станції шпангоутів
    stations: list[tuple[FormerKind, float]] = [
        # паз носового шпангоута — не ближче min_web до переднього краю борту
        (FormerKind.nose, x_nose + former_t / 2 + 2 * min_web),
        (FormerKind.ballast, x_nose + fs.ballast_bay_length),
    ]
    x_servo = -fs.servo_bay_length
    free = spec.free_flight
    # шпангоут серво — лише якщо між ним і шпангоутом баласту вміщується акумулятор
    # (і не менше 20 мм): інакше відсік акумулятора виходив коротшим за сам акумулятор
    bat = project.components.get(spec.components.battery or "")
    battery_len = bat.size.x if bat and bat.size else 0.0
    if not free and x_servo - stations[-1][1] - former_t >= max(20.0 - former_t, battery_len):
        stations.append((FormerKind.servo, x_servo))
    stations += [(FormerKind.wing_le, 0.0), (FormerKind.wing_te, chord)]
    # останній шпангоут — де внутрішня ширина ще ≥ мінімуму
    xs_aft = x[x > chord]
    ok = [xx for xx in xs_aft if inner_w(xx) >= fs.former_min_inner_width]
    x_last = float(ok[-1]) if ok else chord
    x_last = min(x_last, x_end - former_t)
    if x_last > chord + 20:
        n = max(1, math.ceil((x_last - chord) / fs.former_pitch_max - 1e-9))
        for k in range(1, n + 1):
            xx = chord + k * (x_last - chord) / n
            stations.append((FormerKind.tail if k == n else FormerKind.fill, xx))

    formers = []
    for i, (kind, xx) in enumerate(stations):
        in_wing_x = 0.0 <= xx <= chord
        # верх — найнижча точка верхнього краю в межах товщини шпангоута: під крилом
        # ложемент опускається вже на першому міліметрі, і плаский верх зайшов би в крило
        span = np.linspace(xx - former_t / 2, xx + former_t / 2, 7)
        z_top = float(np.interp(span, x, top_edge).min()) - (0.0 if in_wing_x else deck_t)
        z_bot = float(np.interp(xx, x, bottom)) + bottom_t
        w_in = inner_w(xx)
        if w_in < fs.former_min_inner_width - 1e-9:
            warnings.append(
                f"шпангоут F{i + 1} при x={xx:.0f}: внутрішня ширина {w_in:.1f} мм замала"
            )
        formers.append(Former(f"F-{i + 1:02d}", kind, xx, w_in, wall(xx), z_bot, z_top))

    xs = [st[1] for st in stations]
    if free:
        # вільний політ: лише баласт у носі; решта відсіків порожня
        zones: tuple[Zone, ...] = (Zone("ballast", xs[0] + former_t / 2, xs[1] - former_t / 2),)
    else:
        zones = _rc_zones(stations, xs, x_servo, chord, former_t, warnings)

    dowels = []
    for xx in (-fs.dowel_offset, chord + fs.dowel_offset):
        zz = float(np.interp(xx, x, top_edge)) - fs.dowel_drop
        dowels.append((xx, zz))
        for fr in formers:
            if abs(fr.x - xx) < 0.5 * (former_t + fs.dowel_diameter) + 1:
                warnings.append(f"штир при x={xx:g} перетинає шпангоут {fr.id}")

    return FuselageGeometry(
        x_nose=x_nose,
        x_end=x_end,
        wing_chord=chord,
        wing_incidence_deg=wing_incidence_deg,
        stab_x0=stab_x0,
        stab_x1=stab_x1,
        stab_incidence_deg=stab_incidence_deg,
        doubler_x_end=doubler_end,
        side_t=side_t,
        doubler_t=doubler_t,
        bottom_t=bottom_t,
        deck_t=deck_t,
        formers=tuple(formers),
        zones=zones,
        dowels=tuple(dowels),
        _x=x,
        _top=top,
        _top_edge=top_edge,
        _bottom=bottom,
        _width=width,
        _s=s,
        _s_top=s_top,
        _s_bottom=s_bottom,
        warnings=tuple(warnings),
    )
