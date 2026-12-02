"""Маса й ЦТ моделі з деталей, рейок, компонентів, клею й обтяжки.

Маса деталі = площа контуру × товщина (виміряна) × густина. Густина в кг/м³ →
г/мм³ множенням на 1e-6. Пари дзеркальних деталей (ліва/права) дають Y ЦТ = 0, тож
для них береться y = 0 і маса × кількість.

Обшивка D-box, стінки лонжерона й накладки V ще не є деталями (задача 14), тож тут
вони — оцінки за геометрією (позначені ``estimate``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..config import Project
from ..config.models import RodMaterial, SheetMaterial, StripMaterial, WingConstruction
from ..geometry import FuselageGeometry, StripMember, TailGeometry, WingGeometry
from ..parts2d import Part2D

DENSITY_TO_G_PER_MM3 = 1e-6
_E_X = np.array([1.0, 0.0, 0.0])


@dataclass(frozen=True)
class MassItem:
    id: str
    group: str
    """wing, fuselage, tail, components, covering, glue, ballast."""
    mass: float
    """г, уже з урахуванням кількості."""
    cg: tuple[float, float, float]
    """мм, у системі моделі."""
    estimate: bool = False
    movable: bool = False
    zone: str | None = None
    """Для рухомих компонентів — зона фюзеляжу."""
    length: float = 0.0
    """Довжина рухомого компонента вздовж X (для меж зони)."""


@dataclass(frozen=True)
class Placement:
    """Як деталі розміщені в моделі (кути установки — з аеродинаміки)."""

    wing_incidence_deg: float = 0.0
    wing_le_z: float = 0.0


def total(items: list[MassItem]) -> tuple[float, np.ndarray]:
    m = sum(i.mass for i in items)
    if m <= 0:
        return 0.0, np.zeros(3)
    cg = sum(i.mass * np.asarray(i.cg) for i in items) / m
    return m, np.asarray(cg)


def by_group(items: list[MassItem]) -> dict[str, float]:
    out: dict[str, float] = {}
    for i in items:
        out[i.group] = out.get(i.group, 0.0) + i.mass
    return out


# ------------------------------------------------------------------ допоміжне


def _sheet_mass(project: Project, part: Part2D) -> float:
    m = project.materials[part.material]
    assert isinstance(m, SheetMaterial)
    return (
        part.outline.area * m.thickness.measured * m.density * DENSITY_TO_G_PER_MM3 * part.quantity
    )


def _centroid(part: Part2D) -> tuple[float, float]:
    c = part.outline.centroid
    return c.x, c.y


def _strip_mass(project: Project, member: StripMember) -> float:
    m = project.materials[member.material]
    if isinstance(m, StripMaterial):
        area = m.section.width * m.section.height
    elif isinstance(m, RodMaterial):
        area = math.pi * m.diameter**2 / 4
    else:
        raise ValueError(f"{member.material}: не рейка")
    return area * member.length * m.density * DENSITY_TO_G_PER_MM3 * member.quantity


def _wing_to_model(p: np.ndarray, pl: Placement) -> tuple[float, float, float]:
    """Система крила → модель: поворот на кут установки навколо ПК кореня, підйом на ложемент."""
    a = math.radians(pl.wing_incidence_deg)
    x = p[0] * math.cos(a) + p[2] * math.sin(a)
    z = -p[0] * math.sin(a) + p[2] * math.cos(a) + pl.wing_le_z
    return float(x), 0.0, float(z)


# ------------------------------------------------------------------ крило


def wing_items(
    project: Project,
    wing: WingGeometry,
    ribs: list[Part2D],
    pl: Placement,
    sheeting: list[Part2D] | None = None,
) -> list[MassItem]:
    """Нервюри, рейки, обшивка D-box (деталі або оцінка), стінки й накладки (оцінки)."""
    items = []
    stations = {s.id: s for s in wing.stations}
    for part in ribs:
        st = stations[part.id[:5]]
        u, w = _centroid(part)
        p = st.origin + u * _E_X + w * st.e_n
        items.append(MassItem(part.id, "wing", _sheet_mass(project, part), _wing_to_model(p, pl)))
    for m in wing.members:
        mid = 0.5 * (m.start + m.end)
        items.append(MassItem(m.id, "wing", _strip_mass(project, m), _wing_to_model(mid, pl)))

    if wing.construction is WingConstruction.foam_wrap:
        return items + _foam_wing_items(project, wing, sheeting or [], pl)

    wm = project.spec.wing.materials
    sheet = project.materials[wm.sheeting]
    web = project.materials[wm.shear_web]
    brace = project.materials[wm.dihedral_brace]
    cap = project.materials[wm.spar_cap]
    assert isinstance(sheet, SheetMaterial) and isinstance(web, SheetMaterial)
    assert isinstance(brace, SheetMaterial) and isinstance(cap, StripMaterial)
    k = DENSITY_TO_G_PER_MM3
    spar_back = wing.spar_position  # частка хорди; половина полиці додається нижче

    def dbox_arc(p, t: float) -> float:  # noqa: ANN001 — PanelGeom
        """Довжина контуру профілю (верх + низ) від ПК до задньої грані полиці."""
        af = p.airfoil(t)
        c = p.chord(t)
        frac = spar_back + 0.5 * cap.section.width / c
        m = af.x <= frac
        up = np.column_stack([af.x[m], af.upper[m]]) * c
        lo = np.column_stack([af.x[m], af.lower[m]]) * c
        return float(
            np.sum(np.linalg.norm(np.diff(up, axis=0), axis=1))
            + np.sum(np.linalg.norm(np.diff(lo, axis=0), axis=1))
        )

    skins = {q.id: q for q in sheeting or []}
    for p in wing.panels:
        mid = p.le_point(0.5) + np.array([0.15 * p.chord(0.5), 0.0, 0.0])
        own = [skins[k] for k in (f"W{p.index + 1}-SKT", f"W{p.index + 1}-SKB") if k in skins]
        if own:
            for q in own:
                items.append(
                    MassItem(q.id, "wing", _sheet_mass(project, q), _wing_to_model(mid, pl))
                )
            continue
        area = 0.5 * (dbox_arc(p, 0.0) + dbox_arc(p, 1.0)) * p.length * 2  # дві половини
        items.append(
            MassItem(
                f"W{p.index + 1}-DBOX",
                "wing",
                area * sheet.thickness.measured * sheet.density * k,
                _wing_to_model(mid, pl),
                estimate=True,
            )
        )

    # стінки лонжерона — на центроплані, між полицями
    p0 = wing.panels[0]
    tops = [m for m in wing.members if m.panel == 0 and m.role.value == "spar_cap_top"]
    bots = [m for m in wing.members if m.panel == 0 and m.role.value == "spar_cap_bottom"]
    if tops and bots:
        h0 = float(np.linalg.norm(tops[0].start - bots[0].start)) - cap.section.height
        h1 = float(np.linalg.norm(tops[0].end - bots[0].end)) - cap.section.height
        area = max(0.0, 0.5 * (h0 + h1)) * p0.length * 2
        mid = 0.25 * (tops[0].start + tops[0].end + bots[0].start + bots[0].end)
        items.append(
            MassItem(
                "W1-WEB",
                "wing",
                area * web.thickness.measured * web.density * k,
                _wing_to_model(mid, pl),
                estimate=True,
            )
        )
        for b in wing.braces:
            area_b = 2 * b.length_each_side * max(h0, 1.0)
            pos = np.array([tops[0].start[0], 0.0, 0.5 * (tops[0].start[2] + bots[0].start[2])])
            items.append(
                MassItem(
                    b.id,
                    "wing",
                    area_b * brace.thickness.measured * brace.density * k * b.quantity,
                    _wing_to_model(pos, pl),
                    estimate=True,
                )
            )
    return items


def _foam_wing_items(
    project: Project, wing: WingGeometry, parts: list[Part2D], pl: Placement
) -> list[MassItem]:
    """Крило foam_wrap: обгортальні обшивки (права/ліва) і стінка лонжерона — деталі."""
    items = []
    for q in parts:
        if "-SKIN-" in q.id:
            p = wing.panels[int(q.id[1]) - 1]
            # центр мас обгортальної обшивки ≈ середина панелі, ~45% хорди на хорді
            mid = p.le_point(0.5) + np.array([0.45 * p.chord(0.5), 0.0, 0.0])
            x, y, z = _wing_to_model(mid, pl)
            side = -1.0 if q.id.endswith("-L") else 1.0
            items.append(MassItem(q.id, "wing", _sheet_mass(project, q), (x, side * mid[1], z)))
        elif q.id.startswith("W-KEY"):
            # ключ стику: на лінії лонжерона; кореневий — два шари, зламу — по одному на
            # половину (симетрично — Y центру мас 0)
            yc, zc = _centroid(q)
            p = next(pp for pp in wing.panels if pp.y0 - 1e-9 <= abs(yc) <= pp.y1 + 1e-9)
            t = p.t_of_y(abs(yc))
            xw = p.x_le(t) + wing.spar_position * p.chord(t)
            x, _, z = _wing_to_model(np.array([xw, abs(yc), zc]), pl)
            items.append(MassItem(q.id, "wing", _sheet_mass(project, q), (x, 0.0, z)))
        elif "-WEB-" in q.id:
            yc, zc = _centroid(q)
            # X лінії стінки на розмаху |yc|
            p = next(pp for pp in wing.panels if pp.y0 - 1e-9 <= abs(yc) <= pp.y1 + 1e-9)
            t = p.t_of_y(abs(yc))
            xw = p.x_le(t) + wing.spar_position * p.chord(t)
            x, _, z = _wing_to_model(np.array([xw, abs(yc), zc]), pl)
            items.append(MassItem(q.id, "wing", _sheet_mass(project, q), (x, yc, z)))
    return items


# --------------------------------------------------------------- фюзеляж


def fuselage_items(project: Project, fg: FuselageGeometry, parts: list[Part2D]) -> list[MassItem]:
    items = []
    formers = {f.id: f for f in fg.formers}
    for part in parts:
        a, b = _centroid(part)
        if part.id in ("F-SIDE", "F-DBL") or part.id.startswith("F-DWL"):
            x = float(fg.x_of_s(a))
            pos = (x, 0.0, b)
        elif part.id in formers:
            pos = (formers[part.id].x, 0.0, b)
        elif part.id == "F-BOTTOM":
            x = float(fg.x_of_s_bottom(a))
            pos = (x, 0.0, float(fg.bottom(x)) - fg.bottom_t / 2)
        elif part.id in ("F-DECK", "F-HATCH"):
            x = float(fg.x_of_s_top(a))
            pos = (x, 0.0, float(fg.top_edge(x)) + fg.deck_t / 2)
        elif part.id == "W-LOC":
            # фіксатор крила — приклеєний під коренем крила
            x = float(fg.x_of_s_top(a))
            t = project.materials[part.material].thickness.measured  # type: ignore[union-attr]
            pos = (x, 0.0, float(fg.top_edge(x)) - t / 2)
            items.append(MassItem(part.id, "wing", _sheet_mass(project, part), pos))
            continue
        else:
            continue
        items.append(MassItem(part.id, "fuselage", _sheet_mass(project, part), pos))
    return items


# ---------------------------------------------------------------- оперення


def tail_items(
    project: Project, fg: FuselageGeometry, tg: TailGeometry, parts: list[Part2D]
) -> list[MassItem]:
    items = []
    tan_t = math.tan(math.radians(fg.stab_incidence_deg))
    z0 = float(fg.top(fg.stab_x0))

    def stab_z(x: float) -> float:
        return z0 - (x - fg.stab_x0) * tan_t

    stab_top = tg.stab_z_bottom + tg.stab.thickness
    for part in parts:
        a, b = _centroid(part)
        if part.id in ("T-STAB", "T-ELEV"):
            pos = (a, 0.0, stab_z(a) + tg.stab.thickness / 2)
        elif part.id in ("T-FIN", "T-RUDDER"):
            pos = (a, 0.0, stab_top + b)
        elif part.id == "T-HORN-E":
            pos = (tg.stab.hinge_x, tg.stab.horn_at, tg.stab_z_bottom - tg.stab.horn_arm / 2)
        elif part.id == "T-HORN-R":
            pos = (tg.fin.hinge_x, -tg.fin.horn_arm / 2, stab_top + tg.fin.horn_at)
        elif part.id == "F-SERVO" and tg.servo_tray_x is not None:
            x = 0.5 * sum(tg.servo_tray_x)
            pos = (x, 0.0, 0.5 * (float(fg.bottom(x)) + float(fg.top_edge(x))))
        else:
            continue
        items.append(MassItem(part.id, "tail", _sheet_mass(project, part), pos))
    for rod in tg.pushrods:
        m = project.materials[rod.material]
        assert isinstance(m, RodMaterial | StripMaterial)
        area = (
            math.pi * m.diameter**2 / 4
            if isinstance(m, RodMaterial)
            else m.section.width * m.section.height
        )
        mid = 0.5 * (rod.start + rod.end)
        items.append(
            MassItem(
                rod.id,
                "tail",
                area * rod.length * m.density * DENSITY_TO_G_PER_MM3,
                (float(mid[0]), 0.0, float(mid[2])),
            )
        )
    return items


# ------------------------------------------------------------- компоненти


def component_items(project: Project, fg: FuselageGeometry, tg: TailGeometry) -> list[MassItem]:
    spec = project.spec
    comps = project.components
    items = []

    def z_mid(x: float) -> float:
        return 0.5 * (float(fg.bottom(x)) + fg.bottom_t + float(fg.top_edge(x)))

    xs = 0.5 * sum(tg.servo_tray_x) if tg.servo_tray_x is not None else 0.0
    for i, sid in enumerate(spec.components.servos):
        items.append(
            MassItem(f"C-SERVO{i + 1}", "components", comps[sid].mass, (xs, 0.0, z_mid(xs)))
        )
    # покупні кабанчики (руль висоти й напрямку) і рамка серво
    if spec.components.horn:
        horn = comps[spec.components.horn]
        stab_top = tg.stab_z_bottom + tg.stab.thickness
        items.append(
            MassItem(
                "C-HORN-E",
                "components",
                horn.mass,
                (tg.stab.hinge_x, tg.stab.horn_at, tg.stab_z_bottom - tg.stab.horn_arm / 2),
            )
        )
        items.append(
            MassItem(
                "C-HORN-R",
                "components",
                horn.mass,
                (
                    tg.fin.hinge_x,
                    -tg.fin.thickness / 2 - tg.fin.horn_arm / 2,
                    stab_top + tg.fin.horn_at,
                ),
            )
        )
    if spec.components.servo_tray:
        tray = comps[spec.components.servo_tray]
        items.append(MassItem("C-SERVO-TRAY", "components", tray.mass, (xs, 0.0, z_mid(xs))))
    zones = {z.kind: z for z in fg.zones}
    for key, zone in (("receiver", "receiver"), ("battery", "battery")):
        cid = getattr(spec.components, key)
        if cid is None or zone not in zones:
            continue  # вільний політ — без приймача й акумулятора
        c = comps[cid]
        z = zones[zone]
        length = c.size.x if c.size else 0.0
        x = 0.5 * (z.x0 + z.x1)
        items.append(
            MassItem(
                f"C-{key.upper()}",
                "components",
                c.mass,
                (x, 0.0, z_mid(x)),
                movable=True,
                zone=zone,
                length=length,
            )
        )
    return items


# ------------------------------------------------------------ обтяжка, клей


DOWEL_TAPE_LENGTH = 60.0
"""Довжина смуги скотчу через отвір під паличку, мм."""


def covering_and_glue(
    project: Project,
    wing: WingGeometry,
    fg: FuselageGeometry,
    tg: TailGeometry,
    fus_parts: list[Part2D],
    wood: list[MassItem],
    pl: Placement,
    sheeting: list[Part2D] | None = None,
) -> list[MassItem]:
    """Обтяжка (built_up — термоплівка) або скотч на зовнішніх поверхнях (foam_wrap), і клей."""
    b = project.settings.build
    foam = wing.construction is WingConstruction.foam_wrap
    if foam:
        tape = project.settings.tape
        # смуги скотчу перехльостуються: на 1 мм² поверхні йде width/(width−overlap) мм² скотчу
        coverage = tape.width / (tape.width - tape.overlap)
        g_per_mm2 = tape.g_per_dm2 / 1e4 * coverage
    else:
        g_per_mm2 = b.covering_g_per_dm2 / 1e4
    items = []

    # крило: built_up — обидві поверхні обох половин за планформою; foam_wrap — площа
    # зовнішнього боку обгортальних обшивок (вона й обклеюється)
    area_w, moment = 0.0, np.zeros(3)
    for p in wing.panels:
        a = 0.5 * (p.chord0 + p.chord1) * (p.y1 - p.y0)
        c = p.le_point(0.5) + np.array([0.45 * p.chord(0.5), 0.0, 0.0])
        area_w += a
        moment += a * c
    wing_area = 4 * area_w
    if foam:
        wing_area = sum(q.outline.area for q in sheeting or [] if "-SKIN-" in q.id)
    items.append(
        MassItem(
            "COVER-WING", "covering", wing_area * g_per_mm2, _wing_to_model(moment / area_w, pl)
        )
    )

    stab = tg.stab.outline.area
    fin = tg.fin.outline.area
    cs = tg.stab.outline.centroid.x
    cf = tg.fin.outline.centroid
    items.append(
        MassItem("COVER-STAB", "covering", 2 * stab * g_per_mm2, (cs, 0.0, tg.stab_z_bottom))
    )
    items.append(
        MassItem("COVER-FIN", "covering", 2 * fin * g_per_mm2, (cf.x, 0.0, tg.stab_z_bottom + cf.y))
    )

    side = next((p for p in fus_parts if p.id == "F-SIDE"), None)
    plates = [p for p in fus_parts if p.id in ("F-BOTTOM", "F-DECK", "F-HATCH")]
    if side is not None:
        area_f = 2 * side.outline.area + sum(p.outline.area for p in plates)
        x = float(fg.x_of_s(side.outline.centroid.x))
        items.append(
            MassItem("COVER-FUS", "covering", area_f * g_per_mm2, (x, 0.0, side.outline.centroid.y))
        )
    if foam:
        # другий шар скотчу на бортах біля паличок під гумки: смуга вздовж фюзеляжу через
        # отвір (dowel-reinforcement/02)
        strip = DOWEL_TAPE_LENGTH * project.settings.tape.width
        for x, z in fg.dowels:
            items.append(
                MassItem(f"COVER-DOWEL@{x:.0f}", "covering", 2 * strip * g_per_mm2, (x, 0.0, z))
            )

    wood_m = sum(i.mass for i in wood)
    if wood_m > 0:
        _, cg = total(wood)
        items.append(
            MassItem(
                "GLUE", "glue", b.glue_factor * wood_m, tuple(float(v) for v in cg), estimate=True
            )
        )
    return items
