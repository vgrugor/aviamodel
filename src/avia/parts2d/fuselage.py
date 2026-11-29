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
        pid: str, m: SheetMaterial, x0: float, x1: float, s_of, width_off: float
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
            pid, m.id, poly, fit_label(pid, poly, text_h, prefer="center"), _grain(m, along_x=False)
        )

    # днище — на всю ширину під бортами
    parts.append(plan_plate("F-BOTTOM", bottom_m, fg.x_nose, fg.x_end, fg.s_bottom, 0.0))
    # палуба позаду крила до стабілізатора і люк перед крилом — на всю ширину зверху бортів
    if fg.stab_x0 > fg.wing_chord + 10:
        parts.append(plan_plate("F-DECK", deck_m, fg.wing_chord, fg.stab_x0, fg.s_top, 0.0))
    parts.append(plan_plate("F-HATCH", deck_m, fg.x_nose, 0.0, fg.s_top, 0.0))
    return parts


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
