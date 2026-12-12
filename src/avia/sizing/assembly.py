"""Збирання всієї моделі з project.yaml і перетворення її геометрії на вхід аеродинаміки."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..aero import AircraftAero, Fin, LiftingLine, LiftingSurface, SectionAero, Station
from ..airfoil import Airfoil, AirfoilLibrary, PolarRequest, compute_polar
from ..config import Project
from ..config.models import WingConstruction
from ..geometry import (
    FuselageGeometry,
    TailGeometry,
    WingGeometry,
    build_fuselage,
    build_tail,
    build_wing,
)
from ..mass import MassItem, Placement, mass_items
from ..parts2d import (
    Part2D,
    build_fuselage_parts,
    build_rib_parts,
    build_sheeting_parts,
    build_tail_parts,
)

MU_AIR = 1.81e-5


@dataclass(frozen=True, eq=False)
class Assembly:
    project: Project
    wing: WingGeometry
    ribs: list[Part2D]
    sheeting: list[Part2D]
    fuselage: FuselageGeometry
    fuselage_parts: list[Part2D]
    tail: TailGeometry
    tail_parts: list[Part2D]
    wing_incidence_deg: float
    stab_incidence_deg: float
    notes: tuple[str, ...] = ()
    """Попередження деталей, які не вдалося побудувати (наприклад, нервюра не вміщується)."""

    @property
    def wing_le_z(self) -> float:
        return float(self.fuselage.top(0.0))

    def parts(self) -> list[Part2D]:
        return self.ribs + self.sheeting + self.fuselage_parts + self.tail_parts

    def mass_items(self) -> list[MassItem]:
        return mass_items(
            self.project,
            self.wing,
            self.ribs,
            self.fuselage,
            self.fuselage_parts,
            self.tail,
            self.tail_parts,
            Placement(self.wing_incidence_deg, self.wing_le_z),
            self.sheeting,
        )


def assemble(
    project: Project, library: AirfoilLibrary, wing_inc: float, stab_inc: float
) -> Assembly:
    wing = build_wing(project, library)
    built = build_rib_parts(project, wing)
    # кількість 0 — деталь не вміщується (foam_wrap): прибрати, а попередження зберегти
    ribs = [r for r in built if r.quantity > 0]
    notes = project.spec.control_notes + tuple(
        w for r in built if r.quantity == 0 for w in r.warnings
    )
    sheeting = build_sheeting_parts(project, wing)
    if wing.construction is WingConstruction.foam_wrap:
        from ..parts2d.spar_web import build_spar_web_parts

        sheeting = sheeting + build_spar_web_parts(project, wing)
    fg = build_fuselage(project, library.get(project.spec.wing.root_airfoil), wing_inc, stab_inc)
    fparts = build_fuselage_parts(project, fg)
    tg = build_tail(project, fg)
    tparts = build_tail_parts(project, tg)
    return Assembly(
        project, wing, ribs, sheeting, fg, fparts, tg, tparts, wing_inc, stab_inc, notes
    )


# ------------------------------------------------------------ аеродинаміка


class SectionCache:
    """2D-характеристики профілів за (профіль, Re): поляри рахуються на сітці Re з кроком
    ``re_step``, між вузлами — лінійна суміш двох сусідніх. Округлення до вузла давало
    стрибок поляри на півкроці: на малих Re (~30–40k) якість між вузлами різниться майже
    вдвічі, і ітерації маси/швидкості ходили по колу між двома режимами."""

    def __init__(self, project: Project):
        self.project = project
        self._cache: dict[tuple[int, int], SectionAero] = {}

    def get(self, airfoil: Airfoil, re: float) -> SectionAero:
        step = self.project.settings.sizing.re_step
        if re <= step:
            return self._node(airfoil, step)
        lo = math.floor(re / step) * step
        w = (re - lo) / step
        if w < 1e-6:
            return self._node(airfoil, lo)
        return SectionAero.blend(self._node(airfoil, lo), self._node(airfoil, lo + step), w)

    def _node(self, airfoil: Airfoil, re_r: float) -> SectionAero:
        a = self.project.settings.aero
        key = (id(airfoil), int(re_r))
        if key not in self._cache:
            req = PolarRequest(
                re=re_r,
                ncrit=a.ncrit,
                alpha_min=a.alpha_min,
                alpha_max=a.alpha_max,
                alpha_step=a.alpha_step,
            )
            self._cache[key] = SectionAero.from_polar(
                compute_polar(airfoil, req, timeout=a.xfoil_timeout)
            )
        return self._cache[key]


def _re(v: float, chord_mm: float, rho: float) -> float:
    return rho * v * chord_mm * 1e-3 / MU_AIR


def aircraft_aero(
    asm: Assembly, sections: SectionCache, v: float, x_cg: float, mass: float
) -> AircraftAero:
    """Вхід аеродинаміки: станції на межах панелей крила, пластини оперення, кіль."""
    project = asm.project
    rho = project.settings.aero.air_density
    stations = []
    for i, p in enumerate(asm.wing.panels):
        if i == 0:
            stations.append(
                Station(
                    0.0,
                    p.x_le0,
                    0.0,
                    p.chord0,
                    p.twist0_deg,
                    sections.get(p.airfoil0, _re(v, p.chord0, rho)),
                )
            )
        stations.append(
            Station(
                p.y1,
                p.x_le1,
                p.z(1.0),
                p.chord1,
                p.twist1_deg,
                sections.get(p.airfoil1, _re(v, p.chord1, rho)),
            )
        )
    wing = LiftingSurface("wing", tuple(stations))

    a = project.settings.aero
    flat = SectionAero.thin(a.tail_cl_alpha_factor * 2 * math.pi, a.tail_cl_max, a.tail_cd0)
    s = project.spec.tail.stabilizer
    half = s.span / 2
    z_t = asm.tail.stab_z_bottom + asm.tail.stab.thickness / 2 - asm.wing_le_z
    tip_le = s.x_le + half * math.tan(math.radians(s.sweep_deg))
    htail = LiftingSurface(
        "stab",
        (
            Station(0.0, s.x_le, z_t, s.root_chord, 0.0, flat),
            Station(half, tip_le, z_t, s.tip_chord, 0.0, flat),
        ),
    )
    f = project.spec.tail.fin
    lam = f.tip_chord / f.root_chord
    mac = 2 / 3 * f.root_chord * (1 + lam + lam**2) / (1 + lam)
    z_mac = f.span / 3 * (1 + 2 * lam) / (1 + lam)
    x_ac = f.x_le + z_mac * math.tan(math.radians(f.sweep_deg)) + 0.25 * mac
    area = asm.tail.fin.outline.area
    return AircraftAero(wing, htail, Fin(area, x_ac), x_cg, mass)


def fuselage_np_shift(asm: Assembly, wing_area: float, cl_alpha_per_rad: float) -> float:
    """Зсув NP уперед від фюзеляжу (Gilruth/Perkins & Hage), мм: −K_f·w²·L / (S·a_w[1/°])."""
    kf = asm.project.settings.aero.fuselage_kf
    x = asm.fuselage.grid
    w = float(np.max(asm.fuselage.width(x)))
    length = asm.fuselage.x_end - asm.fuselage.x_nose
    a_deg = cl_alpha_per_rad * math.pi / 180
    return -kf * w**2 * length / (wing_area * a_deg)


def lift_shape(ll: LiftingLine, alpha: float):  # noqa: ANN201
    """Нормована (∫₀^s = 1) форма навантаження по розмаху з несучої лінії."""
    s = 0.5 * ll.b
    y = np.linspace(0.0, s, 400)
    theta = np.arccos(np.clip(y / s, -1, 1))
    g = np.sin(np.outer(theta, ll.n)) @ ll.coeffs(alpha)
    g = np.clip(g, 0, None)
    norm = np.trapezoid(g, y)
    return lambda yy: np.interp(yy, y, g / norm)
