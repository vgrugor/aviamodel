"""Обшивка D-box: верх і низ кожної панелі, розгорнуті на площину.

Обшивка лягає на нервюри від їхнього переднього зрізу (рейка ПК клеїться спереду
до нервюр і обшивки, потім обробляється) до задньої грані полиці лонжерона.
Кромки обшивки на кінцевих станціях панелі — криві профілю (зовнішня поверхня) в
просторі; твірні з'єднують точки з однаковою часткою довжини дуги. Розгортка —
``unfold_ruled``; якщо поверхня помітно не розгортається (закрутка, зміна профілю),
видається попередження.

Система деталі: x — уздовж панелі (від внутрішньої станції), y — уздовж хорди.
Волокна — уздовж розмаху (x).
"""

from __future__ import annotations

import math

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon

from ..config import Project
from ..config.models import SheetMaterial, StripMaterial, WingConstruction
from ..geometry import RibStation, WingGeometry
from .label import fit_label
from .part import Part2D
from .unfold import unfold_ruled

N_POINTS = 60
TOLERANCE = 0.5
"""Допустима похибка розгортки, мм."""


def _surface_curve(st: RibStation, u0: float, u1: float, upper: bool, n: int) -> np.ndarray:
    af = st.airfoil
    c = st.chord
    u = np.linspace(u0, u1, 400)
    v = np.interp(u / c, af.x, af.upper if upper else af.lower) * c
    # закрутка навколо ЗК, як у нервюри
    a = math.radians(-st.twist_deg)
    du = u - c
    uu = c + du * math.cos(a) - v * math.sin(a)
    vv = du * math.sin(a) + v * math.cos(a)
    pts = st.to_3d(np.column_stack([uu, vv]))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(t, s, pts[:, k]) for k in range(3)])


def dbox_curves(
    project: Project, wing: WingGeometry
) -> dict[str, tuple[np.ndarray, np.ndarray, bool]]:
    """3D-краї кожного листа обшивки (система крила): id → (внутрішня станція, зовнішня, верх?)."""
    wm = project.spec.wing.materials
    cap = project.materials[wm.spar_cap]
    le = project.materials[wm.leading_edge]
    assert isinstance(cap, StripMaterial) and isinstance(le, StripMaterial)
    out = {}
    for p in wing.panels:
        ends = [s for s in wing.stations if p.y0 - 1e-9 <= s.y <= p.y1 + 1e-9]
        for upper, suffix in ((True, "SKT"), (False, "SKB")):
            curves = []
            for st in (ends[0], ends[-1]):
                u1 = wing.spar_position * st.chord + 0.5 * cap.section.width
                curves.append(_surface_curve(st, le.section.width, u1, upper, N_POINTS))
            out[f"W{p.index + 1}-{suffix}"] = (curves[0], curves[1], upper)
    return out


def dbox_station_curves(
    project: Project, wing: WingGeometry
) -> dict[str, tuple[list[np.ndarray], bool]]:
    """3D-краї обшивки на кожній нервюрі панелі: обшивка прилягає до всіх нервюр,
    тож 3D-тіло будується по них усіх (розгортка — по кінцевих, див. ``dbox_curves``)."""
    wm = project.spec.wing.materials
    cap = project.materials[wm.spar_cap]
    le = project.materials[wm.leading_edge]
    assert isinstance(cap, StripMaterial) and isinstance(le, StripMaterial)
    out = {}
    for p in wing.panels:
        sts = [s for s in wing.stations if p.y0 - 1e-9 <= s.y <= p.y1 + 1e-9]
        for upper, suffix in ((True, "SKT"), (False, "SKB")):
            curves = [
                _surface_curve(
                    st,
                    le.section.width,
                    wing.spar_position * st.chord + 0.5 * cap.section.width,
                    upper,
                    N_POINTS,
                )
                for st in sts
            ]
            out[f"W{p.index + 1}-{suffix}"] = (curves, upper)
    return out


def build_sheeting_parts(project: Project, wing: WingGeometry) -> list[Part2D]:
    if wing.construction is WingConstruction.foam_wrap:
        from .wrap_skin import build_wrap_skin_parts

        return build_wrap_skin_parts(project, wing)
    sheet = project.materials[project.spec.wing.materials.sheeting]
    assert isinstance(sheet, SheetMaterial)
    th = project.settings.parts.engrave_text_height
    grain = None if sheet.grain == "none" else 0.0
    parts = []
    for pid, (ca, cb, _) in dbox_curves(project, wing).items():
        unf = unfold_ruled(ca, cb)
        poly = Polygon(np.vstack([unf.a, unf.b[::-1]])).buffer(0)
        minx, miny = poly.bounds[0], poly.bounds[1]
        poly = affinity.translate(poly, -minx, -miny)  # x уздовж панелі від 0
        warnings = []
        if unf.max_error > TOLERANCE:
            warnings.append(
                f"{pid}: поверхня не розгортається точно (похибка {unf.max_error:.2f} мм) — "
                "обшивку доведеться підгонити"
            )
        label = fit_label(pid, poly, th, prefer="center")
        parts.append(Part2D(pid, sheet.id, poly, label, grain, tuple(warnings), 2))
    return parts
