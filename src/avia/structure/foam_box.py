"""Наближена міцність крила foam_wrap: коробка «обшивка XPS + скотч + стінка» (ADR-0008).

Переріз на кожній станції — композит у площині нервюри:
- обгортальна обшивка по всьому контуру профілю: шар піни ``t_f`` під зовнішньою
  поверхнею і плівка скотчу ``t_t`` на ній;
- стінка лонжерона (піна) між обшивками.

Згин — балка Ейлера-Бернуллі з приведенням за модулями (E скотчу ≫ E піни): нейтральна
вісь і EI з ∑E·A; кривина κ = M / EI; деформація ε = κ·(z − z_н.в.).

Межі деформації (з коефіцієнтом безпеки):
- згори (стиск): менша з — зморщування плівки на м'якій основі (Hoff–Mautner,
  σ_wr = 0.5·(E_t·E_f·G_f)^(1/3)) і зминання піни ``compressive_strength.foam``;
- знизу (розтяг): розрив скотчу (розривне зусилля на см ширини / товщину);
- стінка — зсув усієї перерізувальної сили (консервативно: обшивка зсуву не несе).

Модулі й міцності XPS-підкладки довідкові — їх уточнює тест балки (калібрування).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from shapely.geometry import LinearRing

from ..config import Project
from ..config.models import SheetMaterial
from ..geometry import RibStation, WingGeometry
from ..parts2d.foam_ribs import foam_rib_body, web_slot_bounds
from .spar import G, SparCheck, SparStation, elliptic_shape, shear_moment

APPROX_NOTE = (
    "наближена оцінка: композит XPS + скотч, модулі й міцності довідкові — "
    "перевірте тестом балки (calibration.yaml → beam_tests) і випробуванням"
)


def wrinkling_stress(e_face: float, e_core: float, g_core: float) -> float:
    """Напруження зморщування тонкого шару на м'якій основі (Hoff–Mautner), МПа."""
    return 0.5 * (e_face * e_core * g_core) ** (1.0 / 3.0)


def tape_strength(project: Project) -> float:
    """Розривне напруження скотчу, МПа: (Н/см) / (10 мм/см · товщина)."""
    t = project.settings.tape
    return t.tensile_n_per_cm / (10.0 * t.thickness)


def section(
    project: Project,
    wing: WingGeometry,
    st: RibStation,
    web_override: tuple[float, float, float] | None = None,
) -> tuple[float, float, float, float, float]:
    """(EI, z_низу, z_н.в., z_верху, висота стінки) перерізу станції; z — фізична w нервюри.

    ``web_override`` — (товщина, z низу, z верху) деталі замість стінки (ключ стику)."""
    fs, tp = project.settings.foam, project.settings.tape
    skin = project.materials[project.spec.wing.materials.skin]
    web = project.materials[project.spec.wing.materials.spar_web]
    assert isinstance(skin, SheetMaterial) and isinstance(web, SheetMaterial)
    tf, tt, tw = skin.thickness.measured, tp.thickness, web.thickness.measured
    ef, et = fs.modulus, tp.modulus

    pts = st.airfoil.loop() * st.chord
    pts[:, 1] *= st.v_scale
    ring = LinearRing(pts)
    sign = 1.0 if ring.is_ccw else -1.0
    a, b = pts[:-1], pts[1:]
    d = b - a
    ds = np.linalg.norm(d, axis=1)
    keep = ds > 1e-9
    a, d, ds = a[keep], d[keep], ds[keep]
    mid = a + 0.5 * d
    # зовнішня нормаль: для обходу проти годинникової — (dy, −dx)
    n_out = sign * np.column_stack([d[:, 1], -d[:, 0]]) / ds[:, None]
    z_foam = (mid - n_out * tf / 2)[:, 1]
    z_tape = (mid + n_out * tt / 2)[:, 1]
    ea = [ef * tf * ds, et * tt * ds]
    zs = [z_foam, z_tape]

    if web_override is not None:
        tw, lo, hi = web_override
    else:
        body, u = foam_rib_body(project, wing, st)
        lo, _, hi = web_slot_bounds(body, u) if not body.is_empty else (0.0, 0.0, 0.0)
    h = max(hi - lo, 0.0)
    ea.append(np.array([ef * tw * h]))
    zs.append(np.array([0.5 * (lo + hi)]))

    ea_all = np.concatenate(ea)
    z_all = np.concatenate(zs)
    z_na = float(np.sum(ea_all * z_all) / np.sum(ea_all))
    ei = float(np.sum(ea_all * (z_all - z_na) ** 2) + ef * tw * h**3 / 12)
    return ei, float(pts[:, 1].min()), z_na, float(pts[:, 1].max()), h


def check_foam_box(
    project: Project,
    wing: WingGeometry,
    mass_g: float,
    shape: Callable[[np.ndarray], np.ndarray] | None = None,
) -> SparCheck:
    st_s = project.settings.structure
    fs, tp = project.settings.foam, project.settings.tape
    sf = st_s.safety_factor
    warnings: list[str] = []
    fc = st_s.compressive_strength.get("foam")
    fsh = st_s.shear_strength.get("foam")
    if fc is None or fsh is None:
        warnings.append("немає міцності 'foam' у settings.structure — крило вважається непройденим")
    eps_c = min(
        wrinkling_stress(tp.modulus, fs.modulus, fs.shear_modulus) / tp.modulus,
        (fc or 0.0) / fs.modulus,
    )
    eps_t = tape_strength(project) / tp.modulus

    half = wing.half_span
    lift = st_s.load_factor * mass_g * 1e-3 * G
    q = shape or elliptic_shape(half)
    y, v, m = shear_moment(lambda yy: 0.5 * lift * q(yy), half)
    web = project.materials[project.spec.wing.materials.spar_web]
    assert isinstance(web, SheetMaterial)

    rows = []
    for st in wing.stations:
        vi, mi = float(np.interp(st.y, y, v)), float(np.interp(st.y, y, m))
        ei, z_lo, z_na, z_hi, h = section(project, wing, st)
        kappa = mi / ei if ei > 0 else math.inf
        e_top, e_bot = kappa * (z_hi - z_na), kappa * (z_na - z_lo)
        m_top = eps_c / (e_top * sf) - 1 if e_top > 0 else math.inf
        m_bot = eps_t / (e_bot * sf) - 1 if e_bot > 0 else math.inf
        tau = vi / (web.thickness.measured * h) if h > 0 else math.inf
        web_margin = (fsh or 0.0) / (tau * sf) - 1 if tau > 0 else math.inf
        stress = e_top * tp.modulus  # напруження в скотчі згори
        rows.append(SparStation(st.y, vi, mi, h, stress, min(m_top, m_bot), tau, web_margin))

    loaded = [r for r in rows if r.moment > 1e-9] or rows
    worst = min(loaded, key=lambda r: r.margin)
    web_margins = [r.web_margin for r in rows if r.web_margin is not None and r.web_shear]
    return SparCheck(
        "XPS + скотч",
        st_s.load_factor,
        lift,
        tuple(rows),
        worst.margin,
        worst.y,
        min(web_margins) if web_margins else None,
        True,
        float("nan"),
        tuple(warnings),
        approx=True,
        note=APPROX_NOTE,
    )
