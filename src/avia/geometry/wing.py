"""3D-геометрія крила: панелі, станції нервюр, рейки, накладки V.

Описується права половина (Y ≥ 0); ліва — дзеркальна (кількість деталей ×2,
крім кореневої нервюри, яка одна на все крило).

Кожна панель має свою систему: ``e_x`` — уздовж хорди назад (X моделі),
``e_s`` — уздовж панелі з урахуванням V, ``e_n`` — нормаль до площини панелі.
Нервюра лежить у площині (e_x, e_n) і має 2D-координати (u, v): u уздовж хорди від
передньої кромки, v уздовж нормалі. До закрутки ПК в (0, 0), ЗК в (c, 0); закрутка
повертає профіль навколо ЗК (як у ``parts2d.rib``), тож ЗК кожної панелі пряма.

Нервюра на зламі V (і коренева) стоїть у бісекторній площині між сусідніми панелями;
її висота масштабується на 1 / cos(ΔΓ/2), щоб профіль збігся з обома панелями.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from ..airfoil import Airfoil, AirfoilLibrary, interpolate
from ..config import Project
from ..config.models import StripMaterial, WingConstruction

Vec = NDArray[np.float64]


class StationKind(StrEnum):
    root = "root"
    """Коренева нервюра (y = 0), одна на все крило."""
    brk = "break"
    """Злам V між панелями."""
    tip = "tip"
    fill = "fill"
    """Рівномірне заповнення між обов'язковими станціями."""


@dataclass(frozen=True, eq=False)
class PanelGeom:
    index: int
    y0: float
    y1: float
    z0: float
    dihedral_deg: float
    chord0: float
    chord1: float
    x_le0: float
    x_le1: float
    twist0_deg: float
    twist1_deg: float
    airfoil0: Airfoil
    airfoil1: Airfoil

    @property
    def gamma(self) -> float:
        return math.radians(self.dihedral_deg)

    @property
    def length(self) -> float:
        """Довжина уздовж панелі (не проєкція)."""
        return (self.y1 - self.y0) / math.cos(self.gamma)

    @property
    def e_s(self) -> Vec:
        return np.array([0.0, math.cos(self.gamma), math.sin(self.gamma)])

    @property
    def e_n(self) -> Vec:
        return np.array([0.0, -math.sin(self.gamma), math.cos(self.gamma)])

    def t_of_y(self, y: float) -> float:
        return (y - self.y0) / (self.y1 - self.y0)

    def chord(self, t: float) -> float:
        return (1 - t) * self.chord0 + t * self.chord1

    def x_le(self, t: float) -> float:
        return (1 - t) * self.x_le0 + t * self.x_le1

    def twist(self, t: float) -> float:
        return (1 - t) * self.twist0_deg + t * self.twist1_deg

    def z(self, t: float) -> float:
        return self.z0 + t * (self.y1 - self.y0) * math.tan(self.gamma)

    def airfoil(self, t: float) -> Airfoil:
        if self.airfoil0 is self.airfoil1:
            return self.airfoil0
        return interpolate(self.airfoil0, self.airfoil1, t)

    def le_point(self, t: float) -> Vec:
        """Передня кромка незакрученої хорди в просторі моделі."""
        y = self.y0 + t * (self.y1 - self.y0)
        return np.array([self.x_le(t), y, self.z(t)])


@dataclass(frozen=True, eq=False)
class RibStation:
    id: str
    kind: StationKind
    heavy: bool
    """Силова нервюра (фанера / подвійна)."""
    panel: int
    """Панель, якій належить станція (для зламу — зовнішня)."""
    t: float
    """Параметр уздовж панелі 0..1."""
    y: float
    s: float
    """Відстань уздовж розмаху, виміряна вздовж панелей від кореня (мм)."""
    chord: float
    twist_deg: float
    airfoil: Airfoil
    origin: Vec
    """ПК незакрученої хорди (точка (u, v) = (0, 0))."""
    e_n: Vec
    """Напрям осі v нервюри (у площині нервюри, ⟂ хорді)."""
    v_scale: float
    """1 / cos(ΔΓ/2) для нервюр у бісекторній площині, інакше 1."""
    quantity: int

    def to_3d(self, uv: NDArray[np.float64]) -> NDArray[np.float64]:
        """2D-точки нервюри (u, v) → простір моделі."""
        uv = np.atleast_2d(uv)
        e_x = np.array([1.0, 0.0, 0.0])
        return self.origin + uv[:, :1] * e_x + (uv[:, 1:2] * self.v_scale) * self.e_n


class StripRole(StrEnum):
    spar_cap_top = "spar_cap_top"
    spar_cap_bottom = "spar_cap_bottom"
    leading_edge = "leading_edge"
    trailing_edge = "trailing_edge"


@dataclass(frozen=True, eq=False)
class StripMember:
    """Рейка вздовж однієї панелі (на праву половину; quantity враховує ліву)."""

    id: str
    role: StripRole
    material: str
    panel: int
    start: Vec
    end: Vec
    """Точки на осі рейки в просторі моделі."""
    chord_fraction: float
    """Де по хорді стоїть вісь рейки (частка); для ПК — 0, для ЗК — 1."""
    quantity: int = 2

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.end - self.start))


@dataclass(frozen=True, eq=False)
class DihedralBrace:
    """Фанерна накладка на лонжерон на стику панелей (або половин крила)."""

    id: str
    material: str
    y: float
    """Положення стику (0 — центр крила)."""
    angle_deg: float
    """Зміна V на стику (повна, між сусідніми панелями)."""
    length_each_side: float
    quantity: int
    """Накладки ставляться з обох боків лонжерона."""


@dataclass(frozen=True, eq=False)
class WingGeometry:
    panels: tuple[PanelGeom, ...]
    stations: tuple[RibStation, ...]
    members: tuple[StripMember, ...]
    braces: tuple[DihedralBrace, ...]
    spar_position: float
    """Частка хорди лонжерона (built_up — полиці, foam_wrap — стінка)."""
    warnings: tuple[str, ...] = field(default=())
    construction: WingConstruction = WingConstruction.built_up

    @property
    def half_span(self) -> float:
        return self.panels[-1].y1


# ------------------------------------------------------------------ побудова


def build_panels(project: Project, library: AirfoilLibrary) -> tuple[PanelGeom, ...]:
    wing = project.spec.wing
    panels = []
    y0, z0 = 0.0, 0.0
    chord0 = wing.root_chord
    x_qc0 = 0.25 * chord0
    twist0 = 0.0
    af0 = library.get(wing.root_airfoil)
    for i, p in enumerate(wing.panels):
        y1 = y0 + p.length
        x_qc1 = x_qc0 + p.length * math.tan(math.radians(p.sweep_deg))
        af1 = library.get(p.tip_airfoil) if p.tip_airfoil else af0
        panel = PanelGeom(
            index=i,
            y0=y0,
            y1=y1,
            z0=z0,
            dihedral_deg=p.dihedral_deg,
            chord0=chord0,
            chord1=p.tip_chord,
            x_le0=x_qc0 - 0.25 * chord0,
            x_le1=x_qc1 - 0.25 * p.tip_chord,
            twist0_deg=twist0,
            twist1_deg=p.twist_deg,
            airfoil0=af0,
            airfoil1=af1,
        )
        panels.append(panel)
        y0, z0 = y1, panel.z(1.0)
        chord0, x_qc0, twist0, af0 = p.tip_chord, x_qc1, p.twist_deg, af1
    return tuple(panels)


def _bisector(n_a: Vec, n_b: Vec) -> tuple[Vec, float]:
    """Нормаль-бісектриса двох площин панелей і масштаб висоти профілю."""
    n = n_a + n_b
    n /= np.linalg.norm(n)
    half = 0.5 * math.acos(float(np.clip(np.dot(n_a, n_b), -1.0, 1.0)))
    return n, 1.0 / math.cos(half)


def build_stations(panels: tuple[PanelGeom, ...], pitch_max: float) -> tuple[RibStation, ...]:
    out: list[RibStation] = []
    s_base = 0.0
    for p in panels:
        n = max(1, math.ceil(p.length / pitch_max - 1e-9))
        for k in range(n + 1):
            if k == 0 and p.index > 0:
                continue  # злам уже доданий як кінець попередньої панелі
            t = k / n
            is_root = p.index == 0 and k == 0
            is_tip = p.index == len(panels) - 1 and k == n
            is_break = k == n and not is_tip
            if is_root:
                # бісектриса між правою панеллю і її дзеркалом — вертикальна площина
                mirror = p.e_n * np.array([1.0, -1.0, 1.0])
                e_n, v_scale = _bisector(p.e_n, mirror)
                kind = StationKind.root
            elif is_break:
                e_n, v_scale = _bisector(p.e_n, panels[p.index + 1].e_n)
                kind = StationKind.brk
            else:
                e_n, v_scale = p.e_n, 1.0
                kind = StationKind.tip if is_tip else StationKind.fill
            # станція зламу належить зовнішній панелі (як її корінь)
            owner = panels[p.index + 1] if is_break else p
            t_owner = 0.0 if is_break else t
            out.append(
                RibStation(
                    id="",
                    kind=kind,
                    heavy=kind in (StationKind.root, StationKind.brk),
                    panel=owner.index,
                    t=t_owner,
                    y=p.y0 + t * (p.y1 - p.y0),
                    s=s_base + t * p.length,
                    chord=owner.chord(t_owner),
                    twist_deg=owner.twist(t_owner),
                    airfoil=owner.airfoil(t_owner),
                    origin=owner.le_point(t_owner),
                    e_n=e_n,
                    v_scale=v_scale,
                    quantity=1 if kind is StationKind.root else 2,
                )
            )
        s_base += p.length
    # нумерація від кореня: W-R00, W-R01, ...
    return tuple(RibStation(**{**st.__dict__, "id": f"W-R{i:02d}"}) for i, st in enumerate(out))


def _airfoil_surface_v(af: Airfoil, x: float, upper: bool) -> float:
    ys = af.upper if upper else af.lower
    return float(np.interp(x, af.x, ys))


def _rotate_twist(u: float, v: float, chord: float, twist_deg: float) -> tuple[float, float]:
    a = math.radians(-twist_deg)
    du, dv = u - chord, v
    return chord + du * math.cos(a) - dv * math.sin(a), du * math.sin(a) + dv * math.cos(a)


def spar_cap_uv(
    station: RibStation, spar_position: float, cap: StripMaterial, sheeting: float, upper: bool
) -> tuple[float, float]:
    """Центр перерізу полиці (u, v) у системі нервюри на цій станції.

    Зовнішня грань полиці лежить під обшивкою D-box: поверхня профілю мінус товщина
    обшивки; центр полиці — ще на половину висоти рейки всередину.
    """
    c = station.chord
    x = spar_position
    surf = _airfoil_surface_v(station.airfoil, x, upper) * c
    inward = -1.0 if upper else 1.0
    v = surf + inward * (sheeting + 0.5 * cap.section.height)
    return _rotate_twist(x * c, v, c, station.twist_deg)


def build_members(
    project: Project, panels: tuple[PanelGeom, ...], stations: tuple[RibStation, ...], spar: float
) -> tuple[StripMember, ...]:
    wm = project.spec.wing.materials
    mats = project.materials
    cap = mats[wm.spar_cap]
    sheet = mats[wm.sheeting]
    assert isinstance(cap, StripMaterial)
    sheeting_t = sheet.thickness.measured  # type: ignore[union-attr]
    out: list[StripMember] = []
    for p in panels:
        ends = [st for st in stations if _covers(st, p)]
        a, b = ends[0], ends[-1]
        for role, upper in ((StripRole.spar_cap_top, True), (StripRole.spar_cap_bottom, False)):
            ua, va = spar_cap_uv(a, spar, cap, sheeting_t, upper)
            ub, vb = spar_cap_uv(b, spar, cap, sheeting_t, upper)
            out.append(
                StripMember(
                    f"W{p.index + 1}-{role.value}",
                    role,
                    cap.id,
                    p.index,
                    a.to_3d(np.array([ua, va]))[0],
                    b.to_3d(np.array([ub, vb]))[0],
                    spar,
                )
            )
        for role, mat, frac in (
            (StripRole.leading_edge, wm.leading_edge, 0.0),
            (StripRole.trailing_edge, wm.trailing_edge, 1.0),
        ):
            pa = a.to_3d(np.array(_rotate_twist(frac * a.chord, 0.0, a.chord, a.twist_deg)))[0]
            pb = b.to_3d(np.array(_rotate_twist(frac * b.chord, 0.0, b.chord, b.twist_deg)))[0]
            out.append(
                StripMember(f"W{p.index + 1}-{role.value}", role, mat, p.index, pa, pb, frac)
            )
    return tuple(out)


def _covers(st: RibStation, p: PanelGeom) -> bool:
    return p.y0 - 1e-9 <= st.y <= p.y1 + 1e-9


def build_braces(
    project: Project, panels: tuple[PanelGeom, ...], length: float
) -> tuple[DihedralBrace, ...]:
    mat = project.spec.wing.materials.dihedral_brace
    out = []
    root_angle = 2 * panels[0].dihedral_deg
    if abs(root_angle) > 1e-9:
        out.append(DihedralBrace("W-BR0", mat, 0.0, root_angle, length, quantity=2))
    for a, b in zip(panels, panels[1:], strict=False):
        angle = b.dihedral_deg - a.dihedral_deg
        if abs(angle) > 1e-9:
            # на кожну половину крила, з обох боків лонжерона
            out.append(DihedralBrace(f"W-BR{b.index}", mat, a.y1, angle, length, quantity=4))
    return tuple(out)


def build_wing(project: Project, library: AirfoilLibrary) -> WingGeometry:
    s = project.settings.wing
    panels = build_panels(project, library)
    stations = build_stations(panels, s.rib_pitch_max)
    if project.spec.wing.construction is WingConstruction.foam_wrap:
        # XPS: рейок і накладок V немає; нервюри зламу й кореня подвійні (ADR-0008) — на
        # них стики обшивки, і кожна половина обшивки лягає на свою нервюру
        stations = tuple(
            replace(st, quantity=2 * st.quantity)
            if st.kind in (StationKind.brk, StationKind.root)
            else st
            for st in stations
        )
        return WingGeometry(
            panels,
            stations,
            (),
            (),
            project.settings.foam.spar_position,
            (),
            WingConstruction.foam_wrap,
        )
    members = build_members(project, panels, stations, s.spar_position)
    braces = build_braces(project, panels, s.dihedral_brace_length)
    warnings = []
    for m in members:
        stock = project.materials[m.material]
        if isinstance(stock, StripMaterial) and m.length > stock.length:
            warnings.append(
                f"{m.id}: потрібна довжина {m.length:.0f} мм більша за рейку {stock.id} "
                f"({stock.length:.0f} мм) — потрібен стик"
            )
    return WingGeometry(panels, stations, members, braces, s.spar_position, tuple(warnings))
