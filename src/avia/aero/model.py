"""Вхідні й вихідні дані аеродинаміки та інтерфейс ``AeroModel`` (ADR-0003).

Модуль не знає про деталі конструкції: ``sizing`` будує ``AircraftAero`` з геометрії.
Одиниці: мм і градуси на вході (як у решті ядра), SI у фізичних результатах
(м/с, Н). Координати моделі: X назад, Y праворуч, Z вгору.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ..airfoil import Polar

Array = NDArray[np.float64]
TWO_PI = 2.0 * np.pi


@dataclass(frozen=True, eq=False)
class SectionAero:
    """Двовимірні характеристики перерізу (з поляри XFOIL або тонкої пластини)."""

    alpha0_deg: float
    cl_alpha: float
    """1/рад."""
    cl_max: float
    cl: Array
    """Сітка CL для cd(cl), cm(cl), зростає."""
    cd: Array
    cm: Array
    """Відносно 1/4 хорди."""

    @classmethod
    def from_polar(cls, p: Polar) -> SectionAero:
        i = int(np.argmax(p.cl))
        cl, cd, cm = p.cl[: i + 1], p.cd[: i + 1], p.cm[: i + 1]
        order = np.argsort(cl)
        return cls(
            p.alpha_zero_lift(), p.cl_alpha(), float(p.cl[i]), cl[order], cd[order], cm[order]
        )

    @classmethod
    def thin(cls, cl_alpha: float = TWO_PI, cl_max: float = 0.8, cd0: float = 0.02) -> SectionAero:
        """Симетричний тонкий переріз (пластина оперення): α0 = 0, cm = 0, cd ≈ const."""
        g = np.array([-cl_max, cl_max])
        return cls(0.0, cl_alpha, cl_max, g, np.full(2, cd0), np.zeros(2))

    @classmethod
    def blend(cls, a: SectionAero, b: SectionAero, w: float) -> SectionAero:
        """Лінійна суміш двох перерізів: ``w`` = 0 — ``a``, 1 — ``b`` (поляри сусідніх Re:
        без стрибка характеристик між кроками сітки Re)."""
        if w <= 0.0:
            return a
        if w >= 1.0:
            return b
        cl_max = (1 - w) * a.cl_max + w * b.cl_max
        g = np.unique(np.concatenate([a.cl, b.cl, [cl_max]]))
        inside = g[(g >= max(a.cl[0], b.cl[0])) & (g <= cl_max)]
        g = inside if len(inside) >= 2 else g
        return cls(
            (1 - w) * a.alpha0_deg + w * b.alpha0_deg,
            (1 - w) * a.cl_alpha + w * b.cl_alpha,
            cl_max,
            g,
            (1 - w) * a.cd_at(g) + w * b.cd_at(g),
            (1 - w) * a.cm_at(g) + w * b.cm_at(g),
        )

    def cd_at(self, cl: Array | float) -> Array:
        return np.interp(cl, self.cl, self.cd)

    def cm_at(self, cl: Array | float) -> Array:
        return np.interp(cl, self.cl, self.cm)


@dataclass(frozen=True, eq=False)
class Station:
    """Переріз несучої поверхні; між станціями все змінюється лінійно."""

    y: float
    x_le: float
    z: float
    chord: float
    twist_deg: float
    """Відносно кореневої хорди поверхні."""
    section: SectionAero


@dataclass(frozen=True, eq=False)
class LiftingSurface:
    """Симетрична несуча поверхня: задано праву половину, корінь при y = 0."""

    name: str
    stations: tuple[Station, ...]
    incidence_deg: float = 0.0
    """Кут кореневої хорди відносно кореневої хорди крила (для крила — 0)."""

    def __post_init__(self) -> None:
        ys = [s.y for s in self.stations]
        if len(ys) < 2 or ys[0] != 0 or any(b <= a for a, b in zip(ys, ys[1:], strict=False)):
            raise ValueError(f"{self.name}: станції мають починатися з y=0 і зростати")


@dataclass(frozen=True)
class Fin:
    """Кіль: для Vv і спіральної стійкості досить площі й положення фокуса."""

    area: float
    """мм²."""
    x_ac: float
    """X фокуса (1/4 САХ кіля), мм."""


@dataclass(frozen=True)
class AircraftAero:
    wing: LiftingSurface
    htail: LiftingSurface
    fin: Fin
    x_cg: float
    mass_g: float


@dataclass(frozen=True)
class Conditions:
    air_density: float = 1.225
    """кг/м³."""
    eta_h: float = 0.9
    """Відношення швидкісного напору на оперенні до набігаючого."""
    cd0_extra: float = 0.01
    """Шкідливий опір фюзеляжу, оперення й іншого, віднесений до площі крила."""
    cl_margin: float = 0.85
    """Розрахунковий CL не більший за цю частку CLmax крила."""


def conditions_from(settings) -> Conditions:  # noqa: ANN001 — avia.config.models.Settings
    a = settings.aero
    return Conditions(a.air_density, a.eta_h, a.cd0_extra, a.cl_margin)


@dataclass(frozen=True)
class Planform:
    area: float
    """Повна площа, мм²."""
    span: float
    aspect_ratio: float
    mac: float
    x_le_mac: float
    y_mac: float
    taper: float
    """c_tip / c_root."""


@dataclass(frozen=True)
class AeroResult:
    wing: Planform
    htail: Planform
    cl_alpha_wing: float
    """1/рад, на кут кореневої хорди."""
    alpha0_wing_deg: float
    span_efficiency: float
    """e при розрахунковому CL."""
    cl_max_wing: float
    alpha_stall_deg: float
    stall_station_y: float
    """Де по розмаху вперше досягається cl_max (мм)."""
    x_ac_wing: float
    cl_alpha_htail: float
    downwash_gradient: float
    x_np: float
    static_margin: float
    vh: float
    vv: float
    dihedral_effective_deg: float
    spiral_b: float
    spiral_b_per_deg: float
    """B на 1° ефективного поліедру: l_v / (b·CL). Потрібний поліедр = B_min / це."""
    cl_design: float
    alpha_design_deg: float
    """Кут кореневої хорди крила до потоку = кут установки крила (фюзеляж по потоку)."""
    htail_incidence_deg: float
    """Кут установки стабілізатора відносно осі фюзеляжу."""
    decalage_deg: float
    v_design: float
    """м/с."""
    sink_design: float
    """м/с."""
    l_over_d: float
    v_stall: float
    """м/с."""
    wing_loading: float
    """г/дм²."""
    re_root_design: float


class AeroModel(Protocol):
    def analyze(self, aircraft: AircraftAero, conditions: Conditions) -> AeroResult: ...
