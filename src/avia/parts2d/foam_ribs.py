"""Нервюри крила foam_wrap (ADR-0008): XPS під обгортальною обшивкою, стінка «у замок».

- Контур — профіль, зменшений на товщину обшивки по всьому периметру (обшивка
  обгортає і верх, і низ, і носок).
- Спереду нервюра йде до внутрішньої поверхні обшивки біля носка; ``foam.rib_nose_min_height``
  > 0 зрізає носок там, де він нижчий.
- Ззаду нервюра йде до місця, де сходяться обшивки (тонкий хвостик лишається), але не
  далі зони склейки біля ЗК (``te_glue_width``); ``foam.rib_tail_min_height`` > 0
  зрізає хвостик там, де він нижчий.
- Проріз «у замок» під стінку лонжерона: знизу до середини висоти нервюри на
  ``foam.spar_position``; стінка має проріз зверху до середини (стінка першою в пази низу
  обшивки, нервюри — згори).
- Виступи (задача 10): на проміжних нервюрах (не корінь, злам, кінець — там краї
  обшивки) по виступу зверху й знизу позаду стінки лонжерона, урівень із зовнішньою
  поверхнею; заходять у наскрізні пази обшивки (``wrap_skin``).
- Стапельних ніжок немає; закрутка завжди 0 (валідація).
- Нервюри зламу й кореня подвійні — кількість уже подвоєна в ``geometry``.
"""

from __future__ import annotations

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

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
    project: Project, wing: WingGeometry, st: RibStation, stretch: bool = True
) -> tuple[BaseGeometry, float]:
    """Тіло нервюри без прорізу (фізичні координати площини нервюри) і u прорізу.

    ``stretch`` — переріз у площині станції (на стику — бісектриса, профіль розтягнутий на
    ``v_scale``); False — переріз перпендикулярно панелі (торцеві нервюри, modular-wing)."""
    fs = project.settings.foam
    skin = _sheet(project, project.spec.wing.materials.skin).thickness.measured
    c = st.chord
    base = Polygon(st.airfoil.loop() * c).buffer(0)
    inner = base.buffer(-skin, join_style="round", quad_segs=8)
    u0 = front_cut(inner, c, fs.rib_nose_min_height)
    u1 = rear_cut(inner, c, fs.rib_tail_min_height, c - fs.te_glue_width)
    body = inner.intersection(box(u0, -BIG, u1, BIG))
    body = affinity.rotate(body, -st.twist_deg, origin=(c, 0.0))
    if stretch:
        body = affinity.scale(body, 1.0, st.v_scale, origin=(0.0, 0.0))
    return body, wing.spar_position * c


def is_joint_rib(st: RibStation) -> bool:
    """Торцева нервюра стику панелей (корінь, злам): подвійна пара, по одній на модуль."""
    return st.kind in (StationKind.root, StationKind.brk)


def joint_rib_sides(
    wing: WingGeometry, st: RibStation
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Для торцевої нервюри кожного модуля правої половини: (e_n панелі, напрям від площини
    стику всередину модуля, нормаль площини стику всередину модуля)."""
    if st.kind is StationKind.root:
        p = wing.panels[0]
        return [(p.e_n, p.e_s, np.array([0.0, 1.0, 0.0]))]
    inner, outer = wing.panels[st.panel - 1], wing.panels[st.panel]
    n = inner.e_s + outer.e_s
    n = n / np.linalg.norm(n)
    return [(inner.e_n, -inner.e_s, -n), (outer.e_n, outer.e_s, n)]


def joint_setback(project: Project, wing: WingGeometry, st: RibStation) -> float:
    """Відступ торцевої нервюри від площини стику, мм: нервюра перпендикулярна своїй панелі
    й не заходить за площину стику (+ ``foam.joint_rib_gap``); стик без кута — 0."""
    if not is_joint_rib(st):
        return 0.0
    body, _ = foam_rib_body(project, wing, st, stretch=False)
    if body.is_empty:
        return 0.0
    # разом з виступами (вони до зовнішньої поверхні — заходили б за площину першими)
    body = unary_union(
        [body, *(rib_tabs(project, wing, st, r) for r in tab_ranges(project, wing, st))]
    )
    w_lo, w_hi = body.bounds[1], body.bounds[3]
    need, angled = 0.0, False
    for e_n, e_in, m in joint_rib_sides(wing, st):
        k = float(np.dot(e_n, m))
        if abs(k) > 1e-9:
            angled = True
        for w in (w_lo, w_hi):
            need = max(need, -w * k / float(np.dot(e_in, m)))
    return need + project.settings.foam.joint_rib_gap if angled else 0.0


def tab_ranges(project: Project, wing: WingGeometry, st: RibStation) -> list[tuple[float, float]]:
    """(u0, u1) виступів нервюри вздовж хорди.

    Проміжна нервюра — один виступ позаду стінки. Нервюра в кишені під ключ (торцева й
    проміжна поряд зі стиком) розрізана ключем на носову й хвостову частини — по виступу на
    кожну: попереду й позаду лінії лонжерона (modular-wing/02). Законцівка — без виступів."""
    from .spar_web import in_pocket

    fs = project.settings.foam
    if fs.rib_tab_length <= 0 or st.kind is StationKind.tip:
        return []
    us = wing.spar_position * st.chord
    half = fs.rib_tab_length / 2
    if in_pocket(project, wing, st):
        return [
            (us - fs.rib_tab_offset - half, us - fs.rib_tab_offset + half),
            (us + fs.rib_tab_offset - half, us + fs.rib_tab_offset + half),
        ]
    if st.kind is not StationKind.fill:
        return []
    return [(us + fs.rib_tab_offset - half, us + fs.rib_tab_offset + half)]


def tab_sides(project: Project) -> tuple[bool, ...]:
    """Боки з виступами (``lower``): низ завжди, верх — якщо ``foam.upper_tabs``."""
    return (True, False) if project.settings.foam.upper_tabs else (True,)


def side_range(project: Project, r: tuple[float, float], lower: bool) -> tuple[float, float]:
    """Ділянка виступу ``r`` (з ``tab_ranges`` — верхній) для верху чи низу: нижній коротший
    на ``foam.rib_tab_lower_shorter`` з тим самим центром — низ нервюри не сплутати з
    верхом (навантаження від натягу обшивки — на верхніх)."""
    if not lower:
        return r
    length = r[1] - r[0]
    new = max(length - project.settings.foam.rib_tab_lower_shorter, 0.4 * length)
    c = 0.5 * (r[0] + r[1])
    return (c - new / 2, c + new / 2)


def _outer(st: RibStation) -> Polygon:
    outer = Polygon(st.airfoil.loop() * st.chord).buffer(0)
    outer = affinity.rotate(outer, -st.twist_deg, origin=(st.chord, 0.0))
    if not is_joint_rib(st):
        outer = affinity.scale(outer, 1.0, st.v_scale, origin=(0.0, 0.0))
    return outer


def tab_mid(st: RibStation, r: tuple[float, float]) -> float:
    """Висота (v) посередині профілю на центрі виступу ``r``: межа верхнього й нижнього."""
    uc = 0.5 * (r[0] + r[1])
    col = _outer(st).intersection(LineString([(uc, -BIG), (uc, BIG)]))
    return 0.5 * (col.bounds[1] + col.bounds[3])


def rib_tabs(
    project: Project, wing: WingGeometry, st: RibStation, r: tuple[float, float]
) -> BaseGeometry:
    """Смуги профілю на ділянці виступу ``r``: разом із тілом нервюри дають виступи зверху
    (``r``; без них, якщо ``foam.upper_tabs`` вимкнено) і знизу (коротший, ``side_range``)
    до зовнішньої поверхні (фізичні координати площини нервюри)."""
    outer = _outer(st)
    mid = tab_mid(st, r)
    lo = side_range(project, r, lower=True)
    strips = [outer.intersection(box(lo[0], -BIG, lo[1], mid))]
    if project.settings.foam.upper_tabs:
        strips.append(outer.intersection(box(r[0], mid, r[1], BIG)))
    return unary_union(strips)


def key_thickness(project: Project, wing: WingGeometry, st: RibStation) -> float:
    """Товщина ключа стику, що проходить крізь нервюру: усі ключі — два склеєні шари
    матеріалу стінки."""
    web = _sheet(project, project.spec.wing.materials.spar_web).thickness.measured
    return 2 * web


def build_foam_rib_parts(project: Project, wing: WingGeometry) -> list[Part2D]:
    from .wing_ribs import thin_web_warnings  # спільна перевірка перемичок

    wm = project.spec.wing.materials
    web = _sheet(project, wm.spar_web)
    th = project.settings.parts.engrave_text_height
    skin = _sheet(project, wm.skin).thickness.measured
    min_h = project.settings.foam.rib_min_height
    out = []
    for st in wing.stations:
        mat = _sheet(project, wm.heavy_rib if st.heavy else wm.rib)
        # торцеві нервюри — перпендикулярно панелі (відступ від стику — joint_setback)
        body, u = foam_rib_body(project, wing, st, stretch=not is_joint_rib(st))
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
        from .spar_web import in_pocket  # цикл імпорту: spar_web бере тіло нервюри звідси

        _, mid, _ = web_slot_bounds(body, u)
        w = web.thickness.measured + mat.laser.fit_clearance
        mw = project.settings.parts.min_web
        ranges = tab_ranges(project, wing, st)
        if in_pocket(project, wing, st):
            # кишеня під ключ: стінки немає, ключ на всю висоту — нервюра розрізана ним на
            # носову (N) і хвостову (T) частини, кожна зі своїм виступом
            kw = key_thickness(project, wing, st) + mat.laser.fit_clearance
            cut = body.difference(box(u - kw / 2, -BIG, u + kw / 2, BIG))
            geoms = [g for g in getattr(cut, "geoms", [cut]) if g.area > 1.0]
            nose = unary_union([g for g in geoms if g.centroid.x < u])
            tail = unary_union([g for g in geoms if g.centroid.x > u])
            pieces = [
                (st.id + "N", nose, [r for r in ranges if r[1] < u]),
                (st.id + "T", tail, [r for r in ranges if r[0] > u]),
            ]
        else:
            outline = body.difference(box(u - w / 2, -BIG, u + w / 2, mid))
            if not isinstance(outline, Polygon):
                parts_ = list(getattr(outline, "geoms", [outline]))
                outline = max(parts_, key=lambda g: g.area)
                warnings.append(
                    f"{st.id}: проріз під стінку розрізав нервюру — залишено більшу частину"
                )
            pieces = [(st.id, outline, ranges)]
        for pid, outline, rs in pieces:
            pw = list(warnings)
            if outline.is_empty:
                pw.append(f"{pid}: частина нервюри порожня — профіль затонкий біля ключа")
                continue
            if not isinstance(outline, Polygon):
                outline = max(outline.geoms, key=lambda g: g.area)
            lo_u, hi_u = outline.bounds[0], outline.bounds[2]
            for r in rs:
                if (
                    r[0] < lo_u + mw
                    or r[1] > hi_u - mw
                    or (r[0] < u + w / 2 + mw and r[1] > u - w / 2 - mw)
                ):
                    pw.append(f"{pid}: виступ не вміщується — без виступу")
                else:
                    outline = outline.union(rib_tabs(project, wing, st, r))
            label = fit_label(pid, outline, th)
            if not label:
                pw.append(f"{pid}: напис не вміщується — не гравіюється")
            grain = None if mat.grain == "none" else 0.0
            # тонкі носок і хвостик лишаються свідомо (rib_nose/tail_min_height) — перемички
            # там не перевіряємо
            fs = project.settings.foam
            inner = Polygon(st.airfoil.loop() * st.chord).buffer(0).buffer(-skin)
            u_a = front_cut(inner, st.chord, mw) if fs.rib_nose_min_height < mw else -BIG
            u_b = (
                rear_cut(inner, st.chord, mw, st.chord - fs.te_glue_width)
                if fs.rib_tail_min_height < mw
                else BIG
            )
            checked = outline.intersection(box(u_a, -BIG, u_b, BIG))
            part = Part2D(pid, mat.id, checked, label, grain, (), st.quantity)
            pw += thin_web_warnings(part, mw)
            out.append(Part2D(pid, mat.id, outline, label, grain, tuple(pw), st.quantity))
    return out
