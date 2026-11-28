"""Нервюри крила foam_wrap (ADR-0008): XPS під обгортальною обшивкою, стінка «у замок».

- Контур — профіль, зменшений на товщину обшивки по всьому периметру (обшивка
  обгортає і верх, і низ, і носок).
- Спереду нервюра зрізана там, де її висота стає меншою за ``foam.rib_min_height``
  (біля носка між обшивками місця немає, а зім'ята піна в згині займає решту).
- Ззаду нервюра закінчується перед зоною склейки обшивки біля ЗК (``te_glue_width``).
- Проріз «у замок» під стінку лонжерона: зверху до середини висоти нервюри на
  ``foam.spar_position``; стінка має проріз знизу до середини (задача 04).
- Стапельних ніжок немає; закрутка завжди 0 (валідація).
- Нервюра зламу подвійна — кількість уже подвоєна в ``geometry``.
"""

from __future__ import annotations

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry

from ..config import Project
from ..config.models import SheetMaterial
from ..geometry import RibStation, WingGeometry
from .label import fit_label
from .part import Part2D

BIG = 1e4


def _sheet(project: Project, mid: str) -> SheetMaterial:
    m = project.materials[mid]
    assert isinstance(m, SheetMaterial)
    return m


def _height_at(poly: BaseGeometry, u: float) -> float:
    col = poly.intersection(LineString([(u, -BIG), (u, BIG)]))
    return 0.0 if col.is_empty else float(col.length)


def front_cut(inner: BaseGeometry, chord: float, min_height: float) -> float:
    """Найменше u, де висота внутрішнього контуру ≥ min_height."""
    for u in np.linspace(0.0, 0.5 * chord, 400):
        if _height_at(inner, u) >= min_height:
            return float(u)
    return 0.5 * chord


def rear_cut(inner: BaseGeometry, chord: float, min_height: float, limit: float) -> float:
    """Найбільше u ≤ limit, де висота внутрішнього контуру ≥ min_height (хвостик нервюри
    перед місцем, де обшивки сходяться, тонший за мінімум — зрізається)."""
    for u in np.linspace(limit, 0.3 * chord, 400):
        if _height_at(inner, u) >= min_height:
            return float(u)
    return 0.3 * chord


def web_slot_bounds(body: BaseGeometry, u: float) -> tuple[float, float, float]:
    """(низ, середина, верх) тіла нервюри на вертикалі u."""
    col = body.intersection(LineString([(u, -BIG), (u, BIG)]))
    lo, hi = col.bounds[1], col.bounds[3]
    return lo, 0.5 * (lo + hi), hi


def foam_rib_body(
    project: Project, wing: WingGeometry, st: RibStation
) -> tuple[BaseGeometry, float]:
    """Тіло нервюри без прорізу (фізичні координати площини нервюри) і u прорізу."""
    fs = project.settings.foam
    skin = _sheet(project, project.spec.wing.materials.skin).thickness.measured
    c = st.chord
    base = Polygon(st.airfoil.loop() * c).buffer(0)
    inner = base.buffer(-skin, join_style="round", quad_segs=8)
    u0 = front_cut(inner, c, fs.rib_min_height)
    u1 = rear_cut(inner, c, fs.rib_min_height, c - fs.te_glue_width)
    body = inner.intersection(box(u0, -BIG, u1, BIG))
    body = affinity.rotate(body, -st.twist_deg, origin=(c, 0.0))
    body = affinity.scale(body, 1.0, st.v_scale, origin=(0.0, 0.0))
    return body, wing.spar_position * c


def build_foam_rib_parts(project: Project, wing: WingGeometry) -> list[Part2D]:
    from .wing_ribs import thin_web_warnings  # спільна перевірка перемичок

    wm = project.spec.wing.materials
    web = _sheet(project, wm.spar_web)
    th = project.settings.parts.engrave_text_height
    skin = _sheet(project, wm.skin).thickness.measured
    min_h = project.settings.foam.rib_min_height
    out = []
    meets: list[float] = []
    for st in wing.stations:
        mat = _sheet(project, wm.heavy_rib if st.heavy else wm.rib)
        body, u = foam_rib_body(project, wing, st)
        warnings: list[str] = []
        t_max = st.airfoil.max_thickness()[0] * st.chord
        if body.is_empty or _height_at(body, u) < min_h:
            # профіль тонший за дві обшивки + мінімальну нервюру — деталі немає
            out.append(
                Part2D(
                    st.id,
                    mat.id,
                    box(0, 0, 1, 1),
                    (),
                    None,
                    (
                        f"{st.id}: нервюра не вміщується — товщина профілю {t_max:.1f} мм, а дві "
                        f"обшивки {2 * skin:g} мм + нервюра ≥ {min_h:g} мм; "
                        "візьміть товщий профіль, більшу хорду або тоншу обшивку",
                    ),
                    0,
                )
            )
            continue
        _, mid, _ = web_slot_bounds(body, u)
        w = web.thickness.measured + mat.laser.fit_clearance
        outline = body.difference(box(u - w / 2, mid, u + w / 2, BIG))
        if not isinstance(outline, Polygon):
            pieces = list(getattr(outline, "geoms", [outline]))
            outline = max(pieces, key=lambda g: g.area)
            warnings.append(
                f"{st.id}: проріз під стінку розрізав нервюру — залишено більшу частину"
            )
        label = fit_label(st.id, outline, th)
        if not label:
            warnings.append(f"{st.id}: напис не вміщується — не гравіюється")
        grain = None if mat.grain == "none" else 0.0
        # де обшивки сходяться: товщина профілю < 2·обшивка — верхню треба сточувати
        th_curve = st.airfoil.thickness() * st.chord
        aft = st.airfoil.x[(th_curve < 2 * skin) & (st.airfoil.x > 0.3)]
        if aft.size:
            meets.append((1 - aft.min()) * st.chord)
        part = Part2D(st.id, mat.id, outline, label, grain, (), st.quantity)
        warnings += thin_web_warnings(part, project.settings.parts.min_web)
        out.append(Part2D(st.id, mat.id, outline, label, grain, tuple(warnings), st.quantity))
    glue = project.settings.foam.te_glue_width
    if meets and max(meets) > glue + 1 and out:
        # одне попередження на крило, на першій нервюрі
        first = out[0]
        note = (
            f"обшивки сходяться за {min(meets):.0f}–{max(meets):.0f} мм до ЗК "
            f"(зона склейки {glue:g} мм) — верхню обшивку доведеться сточувати "
            "на довшій ділянці; товщий профіль це прибере"
        )
        out[0] = Part2D(
            first.id,
            first.material,
            first.outline,
            first.engrave,
            first.grain_deg,
            (*first.warnings, note),
            first.quantity,
        )
    return out
