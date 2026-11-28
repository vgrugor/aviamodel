"""Нервюри крила foam_wrap (ADR-0008): XPS під обгортальною обшивкою, стінка «у замок».

- Контур — профіль, зменшений на товщину обшивки по всьому периметру (обшивка
  обгортає і верх, і низ, і носок).
- Спереду нервюра йде до внутрішньої поверхні обшивки біля носка; ``foam.rib_nose_min_height``
  > 0 зрізає носок там, де він нижчий.
- Ззаду нервюра йде до місця, де сходяться обшивки (тонкий хвостик лишається), але не
  далі зони склейки біля ЗК (``te_glue_width``); ``foam.rib_tail_min_height`` > 0
  зрізає хвостик там, де він нижчий.
- Проріз «у замок» під стінку лонжерона: зверху до середини висоти нервюри на
  ``foam.spar_position``; стінка має проріз знизу до середини (задача 04).
- Виступи (задача 10): на проміжних нервюрах (не корінь, злам, кінець — там краї
  обшивки) по виступу зверху й знизу позаду стінки лонжерона, урівень із зовнішньою
  поверхнею; заходять у наскрізні пази обшивки (``wrap_skin``).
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
from ..geometry import RibStation, StationKind, WingGeometry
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
    """Найменше u, де висота внутрішнього контуру ≥ min_height (0 — без зрізу)."""
    if min_height <= 0:
        return -BIG
    for u in np.linspace(0.0, 0.5 * chord, 400):
        if _height_at(inner, u) >= min_height:
            return float(u)
    return 0.5 * chord


def rear_cut(inner: BaseGeometry, chord: float, min_height: float, limit: float) -> float:
    """Найбільше u ≤ limit, де висота внутрішнього контуру ≥ min_height (хвостик нервюри
    перед місцем, де обшивки сходяться, тонший за мінімум — зрізається). При
    ``min_height`` = 0 — просто ``limit``: контур сам закінчується, де сходяться обшивки."""
    if min_height <= 0:
        return limit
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
    u0 = front_cut(inner, c, fs.rib_nose_min_height)
    u1 = rear_cut(inner, c, fs.rib_tail_min_height, c - fs.te_glue_width)
    body = inner.intersection(box(u0, -BIG, u1, BIG))
    body = affinity.rotate(body, -st.twist_deg, origin=(c, 0.0))
    body = affinity.scale(body, 1.0, st.v_scale, origin=(0.0, 0.0))
    return body, wing.spar_position * c


def tab_range(project: Project, wing: WingGeometry, st: RibStation) -> tuple[float, float] | None:
    """(u0, u1) виступів нервюри вздовж хорди або ``None`` — нервюра без виступів."""
    fs = project.settings.foam
    if fs.rib_tab_length <= 0 or st.kind is not StationKind.fill:
        return None
    uc = wing.spar_position * st.chord + fs.rib_tab_offset
    return uc - fs.rib_tab_length / 2, uc + fs.rib_tab_length / 2


def rib_tabs(project: Project, wing: WingGeometry, st: RibStation) -> BaseGeometry | None:
    """Смуга профілю на ділянці виступів: разом із тілом нервюри дає виступи зверху й
    знизу до зовнішньої поверхні (фізичні координати площини нервюри)."""
    r = tab_range(project, wing, st)
    if r is None:
        return None
    outer = Polygon(st.airfoil.loop() * st.chord).buffer(0)
    outer = affinity.scale(outer, 1.0, st.v_scale, origin=(0.0, 0.0))
    return outer.intersection(box(r[0], -BIG, r[1], BIG))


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
        tabs = rib_tabs(project, wing, st)
        if tabs is not None:
            r = tab_range(project, wing, st)
            assert r is not None
            mw = project.settings.parts.min_web
            if r[0] < u + w / 2 + mw or r[1] > body.bounds[2] - mw:
                warnings.append(
                    f"{st.id}: виступ не вміщується між стінкою й хвостиком — без виступів"
                )
            else:
                outline = outline.union(tabs)
        label = fit_label(st.id, outline, th)
        if not label:
            warnings.append(f"{st.id}: напис не вміщується — не гравіюється")
        grain = None if mat.grain == "none" else 0.0
        # де обшивки сходяться: товщина профілю < 2·обшивка — верхню треба сточувати
        th_curve = st.airfoil.thickness() * st.chord
        aft = st.airfoil.x[(th_curve < 2 * skin) & (st.airfoil.x > 0.3)]
        if aft.size:
            meets.append((1 - aft.min()) * st.chord)
        # тонкі носок і хвостик лишаються свідомо (rib_nose/tail_min_height) — перемички
        # там не перевіряємо
        mw = project.settings.parts.min_web
        fs = project.settings.foam
        inner = Polygon(st.airfoil.loop() * st.chord).buffer(0).buffer(-skin)
        u_a = front_cut(inner, st.chord, mw) if fs.rib_nose_min_height < mw else -BIG
        u_b = (
            rear_cut(inner, st.chord, mw, st.chord - fs.te_glue_width)
            if fs.rib_tail_min_height < mw
            else BIG
        )
        checked = outline.intersection(box(u_a, -BIG, u_b, BIG))
        part = Part2D(st.id, mat.id, checked, label, grain, (), st.quantity)
        warnings += thin_web_warnings(part, mw)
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
