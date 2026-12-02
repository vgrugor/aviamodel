"""Міцність стику панелей foam_wrap з ключем (modular-wing/03).

На стику (корінь, злам) стінки лонжерона немає — її місце в кишенях займає ключ стику
(кореневий — подвійної товщини). Переріз стику — як у ``foam_box``: обшивка XPS зі скотчем
(скотч іде через стик), а замість стінки — ключ (висота — стінка мінус зазор
``foam.key_clearance`` зверху й знизу). Перевіряється:

- згин перерізу стику: зморщування/зминання згори, розрив скотчу знизу (як ``foam_box``);
- зсув ключа всією перерізувальною силою (консервативно: обшивка зсуву не несе);
- зминання піни в кишені — консервативно: увесь момент стику (якщо стик обшивки
  розкриється, тримає лише ключ) ключ передає в модуль парою сил на довжині
  ``foam.key_length`` — трикутна епюра тиску, F = 1.5·M / L на площі товщина × L/2.

Навантаження — як у перевірці лонжерона: еліптичний розподіл, n і коефіцієнт безпеки з
``settings.structure``. Модулі й міцності XPS довідкові — оцінка наближена.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..config import Project
from ..config.models import SheetMaterial, WingConstruction
from ..geometry import StationKind, WingGeometry
from ..parts2d.foam_ribs import foam_rib_body, web_slot_bounds
from .foam_box import section, tape_strength, wrinkling_stress
from .spar import G, elliptic_shape, shear_moment


@dataclass(frozen=True)
class KeyCheck:
    key: str
    """Ключ стику: W-KEY0, W-KEY<n>."""
    y: float
    moment: float
    """Розрахунковий згинальний момент у стику, Н·мм."""
    shear: float
    """Перерізувальна сила, Н."""
    thickness: float
    height: float
    margin_bend: float
    """Згин перерізу стику (обшивка + скотч + ключ)."""
    margin_shear: float
    """Зсув ключа."""
    margin_bearing: float
    """Зминання піни в кишені."""

    @property
    def margin(self) -> float:
        return min(self.margin_bend, self.margin_shear, self.margin_bearing)

    @property
    def weakest(self) -> str:
        return min(
            (
                (self.margin_bend, "згин стику"),
                (self.margin_shear, "зсув ключа"),
                (self.margin_bearing, "зминання кишені"),
            )
        )[1]


def check_joint_keys(project: Project, wing: WingGeometry, mass_g: float) -> list[KeyCheck]:
    from ..parts2d.spar_web import key_id

    fs, tp, ss = project.settings.foam, project.settings.tape, project.settings.structure
    if wing.construction is not WingConstruction.foam_wrap or fs.key_length <= 0:
        return []
    web = project.materials[project.spec.wing.materials.spar_web]
    assert isinstance(web, SheetMaterial)
    sf = ss.safety_factor
    fc = ss.compressive_strength.get("foam", 0.0)
    fsh = ss.shear_strength.get("foam", 0.0)
    eps_c = min(
        wrinkling_stress(tp.modulus, fs.modulus, fs.shear_modulus) / tp.modulus, fc / fs.modulus
    )
    eps_t = tape_strength(project) / tp.modulus

    half = wing.half_span
    lift = ss.load_factor * mass_g * 1e-3 * G
    q = elliptic_shape(half)
    y, v, m = shear_moment(lambda yy: 0.5 * lift * q(yy), half)

    def margin(capacity: float, demand: float) -> float:
        return capacity / (demand * sf) - 1 if demand > 0 else math.inf

    out = []
    for st in wing.stations:
        if st.kind not in (StationKind.root, StationKind.brk):
            continue
        body, u = foam_rib_body(project, wing, st)
        if body.is_empty:
            continue
        lo, _, hi = web_slot_bounds(body, u)
        lo, hi = lo + fs.key_clearance, hi - fs.key_clearance
        tk = web.thickness.measured * (2 if st.kind is StationKind.root else 1)
        hk = max(hi - lo, 0.0)
        mi, vi = float(np.interp(st.y, y, m)), float(np.interp(st.y, y, v))
        ei, z_lo, z_na, z_hi, _ = section(project, wing, st, web_override=(tk, lo, hi))
        kappa = mi / ei if ei > 0 else math.inf
        e_top, e_bot = kappa * (z_hi - z_na), kappa * (z_na - z_lo)
        m_bend = min(margin(eps_c, e_top), margin(eps_t, e_bot))
        tau = vi / (tk * hk) if hk > 0 else math.inf
        L = fs.key_length
        sigma_b = 1.5 * mi / L / (tk * L / 2)
        out.append(
            KeyCheck(
                key_id(st),
                float(st.y),
                mi,
                vi,
                tk,
                hk,
                m_bend,
                margin(fsh, tau),
                margin(fc, sigma_b),
            )
        )
    return out


def key_warnings(checks: list[KeyCheck]) -> list[str]:
    return [
        f"ключ стику {c.key} (y = {c.y:.0f} мм): запас {c.margin:+.0%} ({c.weakest}) — "
        "довший ключ (foam.key_length), ширший скотч через стик або товща стінка лонжерона"
        for c in checks
        if c.margin < 0
    ]
