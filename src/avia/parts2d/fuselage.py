"""Деталі коробчастого фюзеляжу: борти, дублери, шпангоути, днище, палуба, люк.

З'єднання: шипи шпангоутів проходять крізь пази в бортах (і дублерах). Шип лежить у
площині шпангоута, тож саме шпангоут дає шип, а борт — паз (в описі задачі навпаки,
але борт не може мати шип, перпендикулярний своїй площині).

Системи координат деталей:
- борт і дублер: (s, z) — розгортка вздовж борту в плані й висота;
- шпангоут: (y, z) — поперек фюзеляжу й висота;
- днище, палуба, люк: (s, y) — розгортка вздовж нахилу верху/низу й поперек.
"""

from __future__ import annotations

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from ..config import Project
from ..config.models import MaterialKind, SheetMaterial
from ..geometry.fuselage import FormerKind, FuselageGeometry
from .label import fit_label
from .part import Part2D

_CORNER_R = 3.0


def _sheet(project: Project, mid: str) -> SheetMaterial:
    m = project.materials[mid]
    assert isinstance(m, SheetMaterial)
    return m


def _grain(m: SheetMaterial, along_x: bool) -> float | None:
    if m.grain == "none":
        return None
    return 0.0 if along_x else 90.0


def tab_height(fg: FuselageGeometry, project: Project, i: int) -> float:
    fr = fg.formers[i]
    return project.settings.fuselage.former_tab_fraction * (fr.z_top - fr.z_bottom)


def build_fuselage_parts(project: Project, fg: FuselageGeometry) -> list[Part2D]:
    fm = project.spec.fuselage.materials
    text_h = project.settings.parts.engrave_text_height
    side_m, doubler_m = _sheet(project, fm.side), _sheet(project, fm.doubler)
    former_m = _sheet(project, fm.former)
    bottom_m, deck_m = _sheet(project, fm.bottom), _sheet(project, fm.deck)

    x = fg.grid
    side_poly = Polygon(
        np.vstack(
            [
                np.column_stack([fg.s(x), fg.top_edge(x)]),
                np.column_stack([fg.s(x[::-1]), fg.bottom(x[::-1])]),
            ]
        )
    ).buffer(0)

    def holes(material: SheetMaterial, x_max: float) -> list[Polygon]:
        out = []
        cl = material.laser.fit_clearance
        ft = former_m.thickness.measured
        for i, fr in enumerate(fg.formers):
            if fr.x > x_max + 1e-9:
                continue
            th = tab_height(fg, project, i)
            zc = 0.5 * (fr.z_top + fr.z_bottom)
            sc = float(fg.s(fr.x))
            out.append(
                box(sc - (ft + cl) / 2, zc - (th + cl) / 2, sc + (ft + cl) / 2, zc + (th + cl) / 2)
            )
        d = project.settings.fuselage.dowel_diameter + cl
        for xx, zz in fg.dowels:
            if xx <= x_max + 1e-9:
                out.append(Point(float(fg.s(xx)), zz).buffer(d / 2, quad_segs=16))
        return out

    parts: list[Part2D] = []
    side_zones, bottom_zones = _joint_zones(project, fg, former_m, side_m)

    side = side_poly.difference(unary_union(holes(side_m, fg.x_end)))
    parts.append(
        Part2D(
            "F-SIDE",
            side_m.id,
            side,
            fit_label("F-SIDE", side, text_h, prefer="back"),
            _grain(side_m, along_x=True),
            quantity=2,
            # борти з піни обклеюються скотчем ззовні — ліва й права дзеркальні
            mirrored_pair=side_m.kind is MaterialKind.foam,
            cut_zones=side_zones,
        )
    )

    s_dbl = float(fg.s(fg.doubler_x_end))
    doubler = side_poly.intersection(box(-1e5, -1e5, s_dbl, 1e5))
    doubler = doubler.difference(unary_union(holes(doubler_m, fg.doubler_x_end)))
    parts.append(
        Part2D(
            "F-DBL",
            doubler_m.id,
            doubler,
            fit_label("F-DBL", doubler, text_h, prefer="center"),
            _grain(doubler_m, along_x=True),
            quantity=2,
        )
    )

    parts += _dowel_pads(project, fg, former_m, text_h)

    for i in range(len(fg.formers)):
        parts.append(_former(project, fg, i, former_m, text_h))

    def plan_plate(
        pid: str,
        m: SheetMaterial,
        x0: float,
        x1: float,
        s_of,
        width_off: float,
        cut_zones: tuple[tuple[float, float], ...] = (),
    ) -> Part2D:
        xs = x[(x >= x0) & (x <= x1)]
        xs = np.unique(np.concatenate([[x0], xs, [x1]]))
        half = 0.5 * fg.width(xs) - width_off
        poly = Polygon(
            np.vstack(
                [
                    np.column_stack([s_of(xs), half]),
                    np.column_stack([s_of(xs[::-1]), -half[::-1]]),
                ]
            )
        ).buffer(0)
        return Part2D(
            pid,
            m.id,
            poly,
            fit_label(pid, poly, text_h, prefer="center"),
            _grain(m, along_x=False),
            cut_zones=cut_zones,
        )

    # днище — на всю ширину під бортами
    parts.append(
        plan_plate("F-BOTTOM", bottom_m, fg.x_nose, fg.x_end, fg.s_bottom, 0.0, bottom_zones)
    )
    # палуба позаду крила до стабілізатора і люк перед крилом — на всю ширину зверху бортів
    if fg.stab_x0 > fg.wing_chord + 10:
        parts.append(plan_plate("F-DECK", deck_m, fg.wing_chord, fg.stab_x0, fg.s_top, 0.0))
    parts.append(plan_plate("F-HATCH", deck_m, fg.x_nose, 0.0, fg.s_top, 0.0))
    loc = wing_locator(project, fg, former_m, text_h)
    if loc is not None:
        parts.append(loc)
    return parts


def _joint_zones(
    project: Project, fg: FuselageGeometry, former_m: SheetMaterial, side_m: SheetMaterial
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    """Де різати борт і днище, якщо вони довші за лист (X — у системі деталі).

    Борт — під дублером, з перекриттям ``joint_doubler_overlap`` з обох боків і не ближче
    ``2·min_web`` до пазів шпангоутів та отворів паличок. Днище — під шпангоутом (стик
    підпирає його торець) і не ближче ``joint_stagger`` до зони стиків бортів."""
    fs = project.settings.fuselage
    min_web = project.settings.parts.min_web
    cl = side_m.laser.fit_clearance
    lap = fs.joint_doubler_overlap
    x0, x1 = fg.x_nose + lap, fg.doubler_x_end - lap
    keep_out = [
        (fr.x, 0.5 * (former_m.thickness.measured + cl) + 2 * min_web) for fr in fg.formers
    ] + [(xx, 0.5 * (fs.dowel_diameter + cl) + 2 * min_web) for xx, _ in fg.dowels]
    side_x: list[tuple[float, float]] = [(x0, x1)] if x1 > x0 else []
    for c, r in keep_out:
        side_x = [
            seg
            for a, b in side_x
            for seg in ((a, min(b, c - r)), (max(a, c + r), b))
            if seg[1] > seg[0]
        ]
    side = tuple((float(fg.s(a)), float(fg.s(b))) for a, b in side_x)

    def far(x: float) -> bool:
        return all(x < a - fs.joint_stagger or x > b + fs.joint_stagger for a, b in side_x)

    under_former = [fr.x for fr in fg.formers if far(fr.x)]
    if under_former:
        bottom_x = [(x, x) for x in under_former]
    else:
        edges = [fg.x_nose, *(v for a, b in side_x for v in (a, b)), fg.x_end]
        bottom_x = [
            (a + fs.joint_stagger, b - fs.joint_stagger)
            for a, b in zip(edges[::2], edges[1::2], strict=True)
            if b - a > 2 * fs.joint_stagger
        ]
    bottom = tuple((float(fg.s_bottom(a)), float(fg.s_bottom(b))) for a, b in bottom_x)
    return side, bottom


LOCATOR_ID = "W-LOC"


def locator_span(project: Project, fg: FuselageGeometry) -> tuple[float, float, float] | None:
    """(x0, x1, ширина) фіксатора крила або None — шпангоутів під ПК і ЗК немає.

    Торці — на грані шпангоутів під ПК і ЗК крила мінус зазор; ширина — найменший
    внутрішній просвіт між бортами з дублерами на цій ділянці мінус зазор з кожного боку."""
    fs = project.settings.fuselage
    le = [f for f in fg.formers if f.kind is FormerKind.wing_le]
    te = [f for f in fg.formers if f.kind is FormerKind.wing_te]
    if not le or not te:
        return None
    former_t = _sheet(project, project.spec.fuselage.materials.former).thickness.measured
    cl = fs.wing_locator_clearance
    x0 = le[0].x + former_t / 2 + cl
    x1 = te[0].x - former_t / 2 - cl
    xs = np.linspace(x0, x1, 41)
    inner = min(float(fg.width(xx)) - 2 * fg.wall(float(xx)) for xx in xs)
    return x0, x1, inner - 2 * cl


def wing_locator(
    project: Project, fg: FuselageGeometry, m: SheetMaterial, text_h: float
) -> Part2D | None:
    """Фіксатор крила W-LOC (wing-locator/01): горизонтальна пластина під коренем крила.

    Приклеюється до нижньої поверхні крила (згинається по ложементу), западає між борти й
    упирається торцями в шпангоути під ПК і ЗК. Контур — у розгортці верхнього краю борту
    (``s_top``, як палуба), Y — від осі фюзеляжу."""
    from ..config.models import WingConstruction

    # лише крило з XPS (foam_wrap): у наборного крила кореневі нервюри й накладки V
    # заходять у ложемент
    if (
        not project.settings.fuselage.wing_locator
        or project.spec.wing.construction is not WingConstruction.foam_wrap
    ):
        return None
    span = locator_span(project, fg)
    if span is None:
        return None
    x0, x1, w = span
    if w <= 1.0 or x1 <= x0:
        return None
    s0, s1 = float(fg.s_top(x0)), float(fg.s_top(x1))
    r = min(1.0, 0.25 * w)
    poly = box(s0 + r, -w / 2 + r, s1 - r, w / 2 - r).buffer(r, quad_segs=4)
    label = fit_label(LOCATOR_ID, poly, text_h, prefer="center")
    warnings = () if label else (f"{LOCATOR_ID}: напис не вміщується — не гравіюється",)
    return Part2D(LOCATOR_ID, m.id, poly, label, None, warnings, 1)


def _former(
    project: Project, fg: FuselageGeometry, i: int, m: SheetMaterial, text_h: float
) -> Part2D:
    fs = project.settings.fuselage
    fr = fg.formers[i]
    hw = fr.inner_width / 2
    body = box(-hw, fr.z_bottom, hw, fr.z_top)
    th = tab_height(fg, project, i)
    zc = 0.5 * (fr.z_top + fr.z_bottom)
    tabs = [
        box(hw - 0.01, zc - th / 2, hw + fr.wall, zc + th / 2),
        box(-hw - fr.wall, zc - th / 2, -hw + 0.01, zc + th / 2),
    ]
    outline = unary_union([body, *tabs])
    rim = fs.former_rim
    if fr.kind is not FormerKind.nose:
        hole = box(-hw + rim, fr.z_bottom + rim, hw - rim, fr.z_top - rim)
        if hole.bounds[2] - hole.bounds[0] > 10 and hole.bounds[3] - hole.bounds[1] > 10:
            hole = hole.buffer(-_CORNER_R).buffer(_CORNER_R)
            outline = outline.difference(hole)
    label = fit_label(
        fr.id, body.difference(box(-hw + rim, fr.z_bottom + rim, hw - rim, fr.z_top - rim)), text_h
    )
    warnings = () if label else (f"{fr.id}: напис не вміщується — не гравіюється",)
    return Part2D(fr.id, m.id, outline, label, _grain(m, along_x=True), warnings)


PAD_LENGTH = 24.0
"""Довжина накладки під паличку вздовж фюзеляжу, мм."""
PAD_BELOW = 8.0
"""На скільки накладка йде нижче отвору, мм."""
PAD_RADIUS = 3.0


def _dowel_pads(
    project: Project, fg: FuselageGeometry, m: SheetMaterial, text_h: float
) -> list[Part2D]:
    """Накладки F-DWL навколо отворів під палички для гумок: зсередини на дублер, по дві на
    паличку. Система — розгортка борту (s, z), як у борту й дублера. Врівень із верхнім краєм
    борту, обрізані шпангоутами (із зазором) і днищем; отвір — як у борті."""
    fs = project.settings.fuselage
    cl = m.laser.fit_clearance
    ft = _sheet(project, project.spec.fuselage.materials.former).thickness.measured
    d = fs.dowel_diameter
    out = []
    for k, (xx, zz) in enumerate(fg.dowels, start=1):
        sc = float(fg.s(xx))
        x0, x1 = float(fg.x_of_s(sc - PAD_LENGTH / 2)), float(fg.x_of_s(sc + PAD_LENGTH / 2))
        xs = np.linspace(x0, x1, 25)
        # палуба/люк лежать на бортах зверху, днище — під ними: всередині вільно від краю до
        # краю борту; накладка — врівень із верхнім краєм (саме туди гумки виривають паличку)
        top = float(np.min(fg.top_edge(xs)))
        bottom = max(zz - d / 2 - PAD_BELOW, float(np.max(fg.bottom(xs))))
        pad = box(sc - PAD_LENGTH / 2, bottom, sc + PAD_LENGTH / 2, top)
        for fr in fg.formers:  # не налазити на шпангоути
            sf = float(fg.s(fr.x))
            pad = pad.difference(box(sf - ft / 2 - 1.0, -1e5, sf + ft / 2 + 1.0, 1e5))
        pieces = list(getattr(pad, "geoms", [pad]))
        pad = next((g for g in pieces if g.contains(Point(sc, zz))), None)
        if pad is None or pad.is_empty:
            continue
        pad = pad.buffer(-PAD_RADIUS).buffer(PAD_RADIUS)
        pad = pad.difference(Point(sc, zz).buffer((d + cl) / 2, quad_segs=16))
        if pad.is_empty or not pad.contains(Point(sc, zz).buffer((d + cl) / 2 + 1.0).exterior):
            continue  # зовсім немає місця навколо отвору
        pid = f"F-DWL{k}"
        out.append(
            Part2D(pid, m.id, pad, fit_label(pid, pad, min(text_h, 2.5)), _grain(m, True), (), 2)
        )
    return out
