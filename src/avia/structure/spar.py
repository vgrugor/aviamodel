"""Перевірка лонжерона: згин полиць і зсув стінок при розрахунковому перевантаженні.

Модель — консольна балка Ейлера-Бернуллі вздовж півкрила (проєкція на Y; для малих
кутів V різниця нехтовна). Навантаження на розмах q(y) — підйомна сила n·W,
розподілена за формою з несучої лінії або еліптично; розвантаження від власної ваги
крила консервативно не враховується.

Переріз — дві полиці (без внеску обшивки D-box, теж консервативно):
I = 2·(w·h³/12 + A·(d/2)²), σ = M·(d/2 + h/2)/I. Запас = σ_доп / (σ·k_безп) − 1.
Стінки (лише на центроплані) працюють на зсув: τ = V / (t·h_стінки). На панелях
без стінки зсув несе D-box — тут лише повідомлення.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..config import Project
from ..config.models import SheetMaterial, StripMaterial, WingConstruction
from ..geometry import StripRole, WingGeometry

G = 9.80665


@dataclass(frozen=True)
class SparStation:
    y: float
    shear: float
    """Н."""
    moment: float
    """Н·мм."""
    cap_distance: float
    """Між центрами полиць, мм."""
    stress: float
    """МПа, у полиці."""
    margin: float
    web_shear: float | None
    """МПа у стінці, якщо вона є на цій станції."""
    web_margin: float | None


@dataclass(frozen=True)
class SparCheck:
    material: str
    load_factor: float
    lift: float
    """Повна розрахункова підйомна сила, Н."""
    stations: tuple[SparStation, ...]
    min_margin: float
    min_margin_y: float
    min_web_margin: float | None
    fits: bool
    """Чи лишається в нервюрах між пазами полиць перемичка ≥ min_web."""
    min_rib_web: float
    warnings: tuple[str, ...]
    approx: bool = False
    """Наближена оцінка (foam_wrap): звіт це позначає."""
    note: str = ""

    @property
    def ok(self) -> bool:
        web_ok = self.min_web_margin is None or self.min_web_margin >= 0
        return self.min_margin >= 0 and web_ok and self.fits


def elliptic_shape(half_span: float) -> Callable[[np.ndarray], np.ndarray]:
    """Форма навантаження, нормована так, що ∫₀^s q dy = 1."""
    s = half_span
    return lambda y: 4.0 / (math.pi * s) * np.sqrt(np.clip(1 - (y / s) ** 2, 0, None))


def shear_moment(
    q: Callable[[np.ndarray], np.ndarray], half_span: float, n: int = 2001
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """V(y) = ∫_y^s q, M(y) = ∫_y^s V (трапеції від законцівки до кореня)."""
    y = np.linspace(0.0, half_span, n)
    qy = q(y)
    dy = np.diff(y)
    v = np.concatenate([np.cumsum((0.5 * (qy[1:] + qy[:-1]) * dy)[::-1])[::-1], [0.0]])
    m = np.concatenate([np.cumsum((0.5 * (v[1:] + v[:-1]) * dy)[::-1])[::-1], [0.0]])
    return y, v, m


def cap_stress(moment: float, d: float, w: float, h: float) -> float:
    area = w * h
    inertia = 2 * (w * h**3 / 12 + area * (d / 2) ** 2)
    return moment * (d / 2 + h / 2) / inertia


def _cap_distance(wing: WingGeometry, y: float) -> float:
    for p in wing.panels:
        if p.y0 - 1e-9 <= y <= p.y1 + 1e-9:
            t = (y - p.y0) / (p.y1 - p.y0)
            top = next(
                m for m in wing.members if m.panel == p.index and m.role is StripRole.spar_cap_top
            )
            bot = next(
                m
                for m in wing.members
                if m.panel == p.index and m.role is StripRole.spar_cap_bottom
            )
            a = top.start + t * (top.end - top.start)
            b = bot.start + t * (bot.end - bot.start)
            return float(np.linalg.norm(a - b))
    raise ValueError(f"y={y} поза крилом")


def rib_web_at_spar(project: Project, wing: WingGeometry, cap_height: float) -> float:
    """Найменша перемичка нервюри між пазами полиць (по всіх станціях), мм."""
    sheet = project.materials[project.spec.wing.materials.sheeting]
    assert isinstance(sheet, SheetMaterial)
    t = sheet.thickness.measured
    out = math.inf
    for st in wing.stations:
        af, c = st.airfoil, st.chord
        x = wing.spar_position
        thick = (float(np.interp(x, af.x, af.upper)) - float(np.interp(x, af.x, af.lower))) * c
        out = min(out, thick - 2 * t - 2 * cap_height)
    return out


def check_spar(
    project: Project,
    wing: WingGeometry,
    mass_g: float,
    cap_material: str | None = None,
    shape: Callable[[np.ndarray], np.ndarray] | None = None,
) -> SparCheck:
    if wing.construction is WingConstruction.foam_wrap and cap_material is None:
        from .foam_box import check_foam_box

        return check_foam_box(project, wing, mass_g, shape)
    s = project.settings
    st = s.structure
    cap_id = cap_material or project.spec.wing.materials.spar_cap
    cap = project.materials[cap_id]
    assert isinstance(cap, StripMaterial)
    warnings: list[str] = []
    allow = st.compressive_strength.get(cap.kind.value)
    unknown = allow is None
    if unknown:
        # без міцності матеріалу міцність не доведено — перевірка НЕ пройдена
        warnings.append(
            f"немає міцності для виду '{cap.kind.value}' у settings.structure.compressive_strength"
            " — лонжерон вважається непройденим"
        )
        allow = 0.0

    half = wing.half_span
    lift = st.load_factor * mass_g * 1e-3 * G
    q = shape or elliptic_shape(half)
    y, v, m = shear_moment(lambda yy: 0.5 * lift * q(yy), half)

    web_m = project.materials[project.spec.wing.materials.shear_web]
    assert isinstance(web_m, SheetMaterial)
    web_allow = st.shear_strength.get(web_m.kind.value)
    w, h = cap.section.width, cap.section.height

    rows = []
    for station in wing.stations:
        yi = station.y
        vi, mi = float(np.interp(yi, y, v)), float(np.interp(yi, y, m))
        d = _cap_distance(wing, yi)
        sigma = cap_stress(mi, d, w, h)
        margin = (
            allow / (sigma * st.safety_factor) - 1 if sigma > 0 else (-1.0 if unknown else math.inf)
        )
        web_tau = web_margin = None
        if yi <= wing.panels[0].y1 + 1e-9:  # стінки — на центроплані
            web_h = d - h
            if web_h > 0:
                web_tau = vi / (web_m.thickness.measured * web_h)
                if web_allow:
                    web_margin = (
                        web_allow / (web_tau * st.safety_factor) - 1 if web_tau > 0 else math.inf
                    )
        rows.append(SparStation(yi, vi, mi, d, sigma, margin, web_tau, web_margin))

    loaded = [r for r in rows if r.moment > 1e-9]
    worst = min(loaded, key=lambda r: r.margin) if loaded else rows[0]
    web_margins = [r.web_margin for r in rows if r.web_margin is not None and r.web_shear]
    rib_web = rib_web_at_spar(project, wing, h)
    fits = rib_web >= s.parts.min_web - 1e-9
    if not fits:
        warnings.append(
            f"полиці {cap_id} висотою {h:g} мм лишають у нервюрах перемичку {rib_web:.1f} мм "
            f"(< {s.parts.min_web:g})"
        )
    if len(wing.panels) > 1:
        warnings.append("на панелях без стінки лонжерона зсув несе D-box — не перевіряється")
    return SparCheck(
        cap_id,
        st.load_factor,
        lift,
        tuple(rows),
        worst.margin,
        worst.y,
        min(web_margins) if web_margins else None,
        fits,
        rib_web,
        tuple(warnings),
    )


def propose_caps(
    project: Project, wing: WingGeometry, mass_g: float, shape=None
) -> list[tuple[str, SparCheck, float]]:  # noqa: ANN001
    """Усі рейки з materials, що проходять перевірку, від найлегшої: (id, перевірка, г/м)."""
    out = []
    for mid, m in project.materials.items():
        if not isinstance(m, StripMaterial):
            continue
        if m.kind.value not in project.settings.structure.compressive_strength:
            continue
        chk = check_spar(project, wing, mass_g, mid, shape)
        if chk.ok:
            g_per_m = m.section.width * m.section.height * 1000 * m.density * 1e-6
            out.append((mid, chk, g_per_m))
    return sorted(out, key=lambda x: x[2])
