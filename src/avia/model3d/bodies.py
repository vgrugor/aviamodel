"""3D-тіла деталей: плоскі контури, видавлені на товщину й розміщені в моделі; рейки — призми.

Кожна плоска деталь видавлюється у своїй 2D-системі (``extrude_polygon``, w ∈ [0, t]),
а потім кожна вершина переводиться в простір моделі функцією, що знає, де ця деталь
стоїть (нервюра — через станцію й кут установки крила, борт — через розгортку тощо).
Пари дзеркальних деталей дають два тіла: ``…-R`` і ``…-L``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import trimesh
from numpy.typing import NDArray
from shapely.geometry import Point, Polygon, box

from ..config.models import RodMaterial, SheetMaterial, StripMaterial, WingConstruction
from ..geometry import StationKind, StripRole
from ..parts2d import Part2D
from ..parts2d.foam_ribs import is_joint_rib, joint_rib_sides, joint_setback
from ..parts2d.sheeting import dbox_station_curves
from ..sizing import Assembly

Array = NDArray[np.float64]
_E_X = np.array([1.0, 0.0, 0.0])
MIRROR = np.diag([1.0, -1.0, 1.0, 1.0])


@dataclass(frozen=True, eq=False)
class Body:
    id: str
    """Екземпляр: id деталі + сторона (``-R``/``-L``), якщо деталей пара."""
    part: str
    kind: str
    """rib, sheeting, strip, side, doubler, pad, former, plate, tail, horn, tray, pushrod."""
    group: str
    """wing, fuselage, tail."""
    material: str
    mesh: trimesh.Trimesh
    collide: bool = True
    """Тяги в перевірку колізій не входять (трасування не моделюється)."""


def _thickness(asm: Assembly, part: Part2D) -> float:
    m = asm.project.materials[part.material]
    assert isinstance(m, SheetMaterial)
    return m.thickness.measured


BEND_SLICE = 20.0
"""Крок нарізки вигнутих деталей перед видавлюванням, мм."""


def _extrude_flat(poly, t: float, mapping: Callable[[Array], Array]) -> trimesh.Trimesh:  # noqa: ANN001
    mesh = trimesh.creation.extrude_polygon(poly, t)
    v = mapping(np.asarray(mesh.vertices, dtype=float))
    out = trimesh.Trimesh(v, mesh.faces, process=False)
    if out.volume < 0:
        out.invert()
    return out


def _extrude(
    part: Part2D, t: float, mapping: Callable[[Array], Array], bent: bool = False
) -> trimesh.Trimesh:
    """Видавлення й розміщення. Для вигнутих деталей (``bent``) контур спершу ріжеться
    на смуги: тріангуляція кладе довгі трикутники через усю деталь, і після вигину вони
    стали б хордами, що зрізають згин і випирають у сусідні деталі."""
    if not bent:
        return _extrude_flat(part.outline, t, mapping)
    minx, miny, maxx, maxy = part.outline.bounds
    xs = np.arange(minx, maxx, BEND_SLICE)
    pieces = []
    for x0 in xs:
        piece = part.outline.intersection(box(x0, miny - 1, x0 + BEND_SLICE, maxy + 1))
        for poly in getattr(piece, "geoms", [piece]):
            if poly.geom_type == "Polygon" and poly.area > 1e-3:
                m = _extrude_flat(poly, t, mapping)
                if not m.is_volume:
                    # майже вироджені вершини на скошеному краю (торець модуля стінки)
                    m = _extrude_flat(poly.simplify(0.01).buffer(0), t, mapping)
                pieces.append(m)
    return trimesh.boolean.union(pieces, engine="manifold")


def _wing_to_model(asm: Assembly) -> Array:
    a = math.radians(asm.wing_incidence_deg)
    rot = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    m = np.eye(4)
    m[:3, :3] = rot
    m[2, 3] = asm.wing_le_z
    return m


def _pair(body: Body, quantity: int) -> list[Body]:
    """Права деталь і (для пар) її дзеркало."""
    if quantity < 2:
        return [body]
    left = body.mesh.copy()
    left.apply_transform(MIRROR)
    return [
        Body(
            body.id + "-R", body.part, body.kind, body.group, body.material, body.mesh, body.collide
        ),
        Body(body.id + "-L", body.part, body.kind, body.group, body.material, left, body.collide),
    ]


# ------------------------------------------------------------------ крило


def _wing_bodies(asm: Assembly) -> list[Body]:
    if asm.wing.construction is WingConstruction.foam_wrap:
        return _foam_wing_bodies(asm)
    out: list[Body] = []
    w2m = _wing_to_model(asm)
    stations = {s.id: s for s in asm.wing.stations}
    for part in asm.ribs:
        st = stations[part.id[:5]]
        t = _thickness(asm, part)
        n = np.cross(_E_X, st.e_n)  # усередину крила (до кореня) для правої половини
        # кінцева нервюра — усередині обшивки: її зовнішня грань на краю обшивки (площині
        # станції), а не середина (інакше половина товщини виступала б назовні)
        # подвійна коренева: права — від площини кореня назовні, ліва — її дзеркало
        shift = {StationKind.tip: 0.0, StationKind.root: t}.get(st.kind, t / 2)

        def mapping(v: Array, st=st, n=n, shift=shift) -> Array:  # noqa: ANN001
            return st.origin + v[:, :1] * _E_X + v[:, 1:2] * st.e_n + (v[:, 2:3] - shift) * n

        mesh = _extrude(part, t, mapping)
        mesh.apply_transform(w2m)
        out += _pair(Body(part.id, part.id, "rib", "wing", part.material, mesh), part.quantity)

    sheet = asm.project.materials[asm.project.spec.wing.materials.sheeting]
    assert isinstance(sheet, SheetMaterial)
    t = sheet.thickness.measured
    for pid, (curves, upper) in dbox_station_curves(asm.project, asm.wing).items():
        segs = [
            _thick_strip(a, b, t, inward=-1.0 if upper else 1.0)
            for a, b in zip(curves, curves[1:], strict=False)
        ]
        mesh = trimesh.boolean.union(segs, engine="manifold") if len(segs) > 1 else segs[0]
        mesh = _clip_to_panel(asm, mesh, int(pid[1]) - 1)
        mesh.apply_transform(w2m)
        out += _pair(Body(pid, pid, "sheeting", "wing", sheet.id, mesh), 2)

    for m in asm.wing.members:
        stock = asm.project.materials[m.material]
        assert isinstance(stock, StripMaterial)
        panel = asm.wing.panels[m.panel]
        if m.role in (StripRole.leading_edge, StripRole.trailing_edge):
            mesh = _edge_strip(asm, m, stock)
        else:
            mesh = _prism(m.start, m.end, stock.section.width, stock.section.height, panel.e_n)
        mesh = _clip_to_panel(asm, mesh, m.panel)
        mesh.apply_transform(w2m)
        out += _pair(Body(m.id, m.id, "strip", "wing", m.material, mesh), m.quantity)
    return out


def _panel_ends(asm: Assembly, panel: int):  # noqa: ANN202
    p = asm.wing.panels[panel]
    ends = [s for s in asm.wing.stations if p.y0 - 1e-9 <= s.y <= p.y1 + 1e-9]
    return ends[0], ends[-1]


def _clip_to_panel(asm: Assembly, mesh: trimesh.Trimesh, panel: int) -> trimesh.Trimesh:
    """Обрізати тіло площинами кінцевих нервюр панелі: на зламі V і в корені рейки й
    обшивка сусідніх панелей сходяться під кутом і інакше перекривалися б клином."""
    sa, sb = _panel_ends(asm, panel)
    # cross(e_x, e_n) напрямлений проти e_s (назовні від кореня); залишаємо бік усередину панелі
    for st, sign in ((sa, -1.0), (sb, 1.0)):
        normal = sign * np.cross(_E_X, st.e_n)
        sliced = trimesh.boolean.intersection(
            [mesh, _halfspace(st.origin, normal)], engine="manifold"
        )
        if not sliced.is_empty:
            mesh = sliced
    return mesh


def _halfspace(origin: Array, normal: Array, size: float = 1e4) -> trimesh.Trimesh:
    """Великий куб, грань якого лежить на площині, а об'єм — з боку ``normal``."""
    n = normal / np.linalg.norm(normal)
    helper = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = u, v, n
    m[:3, 3] = origin + n * size / 2
    cube = trimesh.creation.box((size, size, size))
    cube.apply_transform(m)
    return cube


def _edge_strip(asm: Assembly, member, stock: StripMaterial) -> trimesh.Trimesh:  # noqa: ANN001
    """Рейка ПК/ЗК після обробки: переріз — частина профілю середньої станції панелі
    (ПК — від носка до зрізу нервюр, ЗК — від зрізу до кінця), протягнутий уздовж рейки."""
    from shapely import affinity
    from shapely.geometry import Polygon

    sa, sb = _panel_ends(asm, member.panel)
    mid = min(
        (s for s in asm.wing.stations if sa.y - 1e-9 <= s.y <= sb.y + 1e-9),
        key=lambda s: abs(s.y - 0.5 * (sa.y + sb.y)),
    )
    c = mid.chord
    prof = Polygon(mid.airfoil.loop() * c).buffer(0)
    if member.role is StripRole.leading_edge:
        sec = prof.intersection(box(-1.0, -1e3, stock.section.width, 1e3))
        ref_u = 0.0
    else:
        sec = prof.intersection(box(c - stock.section.width, -1e3, c + 1.0, 1e3))
        ref_u = c
    sec = affinity.rotate(sec, -mid.twist_deg, origin=(c, 0.0))
    sec = affinity.scale(sec, 1.0, mid.v_scale, origin=(0.0, 0.0))
    a = math.radians(-mid.twist_deg)
    ref = np.array([c + (ref_u - c) * math.cos(a), (ref_u - c) * math.sin(a)])
    sec = affinity.translate(sec, -ref[0], -ref[1])
    if sec.geom_type != "Polygon":
        sec = max(getattr(sec, "geoms", [sec]), key=lambda g: g.area)
    d = member.end - member.start
    # подовження на 2 мм з обох боків — надлишок зріже _clip_to_panel
    ext = 2.0 * d / np.linalg.norm(d)
    start, vec = member.start - ext, d + 2 * ext

    def mapping(v: Array) -> Array:
        return start + v[:, :1] * _E_X + v[:, 1:2] * mid.e_n + v[:, 2:3] * vec

    return _extrude_flat(sec, 1.0, mapping)


def _prism(a: Array, b: Array, width: float, height: float, up: Array) -> trimesh.Trimesh:
    """Брусок уздовж a→b: ширина вздовж X (хорди), висота вздовж ``up``."""
    d = b - a
    length = float(np.linalg.norm(d))
    ex = d / length
    wx = _E_X - ex * float(_E_X @ ex)
    wx /= np.linalg.norm(wx)
    hz = np.cross(ex, wx)
    if hz @ up < 0:
        hz = -hz
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = ex, wx, hz
    m[:3, 3] = 0.5 * (a + b)
    box = trimesh.creation.box((length, width, height))
    box.apply_transform(m)
    return box


def _thick_strip(a: Array, b: Array, t: float, inward: float) -> trimesh.Trimesh:
    """Замкнене тіло обшивки: шар «комірок» (i, j, w) між твірними a_i–b_i (j) і на
    товщину t всередину (w). Грані орієнтовані як у кубів параметричного простору;
    якщо відображення перевертає орієнтацію, тіло інвертується за знаком об'єму."""
    n = len(a)
    normal = np.cross(np.gradient(a, axis=0), b - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    sign = np.sign(normal[:, 2].mean()) or 1.0
    normal *= sign * inward  # верхня обшивка — всередину вниз, нижня — вгору

    verts = np.vstack([a, b, a + t * normal, b + t * normal])

    def v(i: int, j: int, w: int) -> int:
        return w * 2 * n + j * n + i

    f = []
    for i in range(n - 1):
        k = i + 1
        f += [[v(i, 0, 0), v(i, 1, 0), v(k, 1, 0)], [v(i, 0, 0), v(k, 1, 0), v(k, 0, 0)]]
        f += [[v(i, 0, 1), v(k, 1, 1), v(i, 1, 1)], [v(i, 0, 1), v(k, 0, 1), v(k, 1, 1)]]
        f += [[v(i, 0, 0), v(k, 0, 0), v(k, 0, 1)], [v(i, 0, 0), v(k, 0, 1), v(i, 0, 1)]]
        f += [[v(i, 1, 0), v(k, 1, 1), v(k, 1, 0)], [v(i, 1, 0), v(i, 1, 1), v(k, 1, 1)]]
    f += [[v(0, 0, 0), v(0, 0, 1), v(0, 1, 1)], [v(0, 0, 0), v(0, 1, 1), v(0, 1, 0)]]
    e = n - 1
    f += [[v(e, 0, 0), v(e, 1, 1), v(e, 0, 1)], [v(e, 0, 0), v(e, 1, 0), v(e, 1, 1)]]
    mesh = trimesh.Trimesh(verts, np.array(f), process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


# ---------------------------------------------------------------- фюзеляж


def _fuselage_bodies(asm: Assembly) -> list[Body]:
    fg = asm.fuselage
    out: list[Body] = []
    formers = {f.id: f for f in fg.formers}
    for part in asm.fuselage_parts:
        t = _thickness(asm, part)
        if part.id in ("F-SIDE", "F-DBL") or part.id.startswith("F-DWL"):
            # борт ззовні, дублер на ньому, накладки під палички — на дублері
            inset = {"F-SIDE": 0.0, "F-DBL": fg.side_t}.get(part.id, fg.side_t + fg.doubler_t)

            def mapping(v: Array, inset=inset, t=t) -> Array:  # noqa: ANN001
                x = fg.x_of_s(v[:, 0])
                y = 0.5 * fg.width(x) - inset - t + v[:, 2]
                return np.column_stack([x, y, v[:, 1]])

            kind = {"F-SIDE": "side", "F-DBL": "doubler"}.get(part.id, "pad")
        elif part.id in formers:
            fr = formers[part.id]

            def mapping(v: Array, fr=fr, t=t) -> Array:  # noqa: ANN001
                return np.column_stack([fr.x - t / 2 + v[:, 2], v[:, 0], v[:, 1]])

            kind = "former"
        elif part.id == "F-BOTTOM":

            def mapping(v: Array, t=t) -> Array:  # noqa: ANN001
                x = fg.x_of_s_bottom(v[:, 0])
                return np.column_stack([x, v[:, 1], fg.bottom(x) - t + v[:, 2]])

            kind = "plate"
        elif part.id in ("F-DECK", "F-HATCH"):

            def mapping(v: Array) -> Array:
                x = fg.x_of_s_top(v[:, 0])
                return np.column_stack([x, v[:, 1], fg.top_edge(x) + v[:, 2]])

            kind = "plate"
        elif part.id == "W-LOC":
            # фіксатор крила — під нижньою поверхнею крила (ложемент), між бортами

            def mapping(v: Array, t=t) -> Array:  # noqa: ANN001
                x = fg.x_of_s_top(v[:, 0])
                return np.column_stack([x, v[:, 1], fg.top_edge(x) - t + v[:, 2]])

            kind = "plate"
        else:
            continue
        mesh = _extrude(part, t, mapping, bent=kind in ("side", "doubler", "pad", "plate"))
        group = "wing" if part.id == "W-LOC" else "fuselage"
        out += _pair(Body(part.id, part.id, kind, group, part.material, mesh), part.quantity)
    return out


# ----------------------------------------------------------------- оперення


def _tail_bodies(asm: Assembly) -> list[Body]:
    fg, tg = asm.fuselage, asm.tail
    out: list[Body] = []
    tan_t = math.tan(math.radians(fg.stab_incidence_deg))
    z0 = float(fg.top(fg.stab_x0))
    ts = asm.project.settings.tail

    def stab_z(x: Array) -> Array:
        return z0 - (x - fg.stab_x0) * tan_t

    t_stab = tg.stab.thickness
    for part in asm.tail_parts:
        t = _thickness(asm, part)
        if part.id in ("T-STAB", "T-ELEV"):

            def mapping(v: Array) -> Array:
                return np.column_stack([v[:, 0], v[:, 1], stab_z(v[:, 0]) + v[:, 2]])

            kind = "tail"
        elif part.id in ("T-FIN", "T-RUDDER"):

            def mapping(v: Array, t=t) -> Array:  # noqa: ANN001
                return np.column_stack(
                    [v[:, 0], v[:, 2] - t / 2, stab_z(v[:, 0]) + t_stab + v[:, 1]]
                )

            kind = "tail"
        elif part.id == "T-HORN-E":
            x0 = tg.stab.hinge_x + ts.hinge_gap / 2 + tg.stab.bevel + 2.0

            def mapping(v: Array, x0=x0, t=t) -> Array:  # noqa: ANN001
                x = x0 + v[:, 0]
                return np.column_stack([x, tg.stab.horn_at + v[:, 2] - t / 2, stab_z(x) - v[:, 1]])

            kind = "horn"
        elif part.id == "T-HORN-R":
            x0 = tg.fin.hinge_x + ts.hinge_gap / 2 + tg.fin.bevel + 2.0

            def mapping(v: Array, x0=x0, t=t) -> Array:  # noqa: ANN001
                x = x0 + v[:, 0]
                z = stab_z(x) + t_stab + tg.fin.horn_at + v[:, 2] - t / 2
                return np.column_stack([x, -tg.fin.thickness / 2 - v[:, 1], z])

            kind = "horn"
        elif part.id == "F-SERVO" and tg.servo_tray_x is not None:
            x0 = tg.servo_tray_x[0]
            cx = 0.5 * sum(tg.servo_tray_x)
            z_tray = 0.5 * (float(fg.bottom(cx)) + float(fg.top_edge(cx)))

            def mapping(v: Array, x0=x0, z_tray=z_tray) -> Array:  # noqa: ANN001
                return np.column_stack([x0 + v[:, 0], v[:, 1], z_tray + v[:, 2]])

            kind = "tray"
        else:
            continue
        group = "fuselage" if part.id == "F-SERVO" else "tail"
        # стабілізатор і кіль лежать на площадці під кутом — площина, але z(x) лінійне: не вигнуті
        mesh = _extrude(part, t, mapping)
        out += _pair(Body(part.id, part.id, kind, group, part.material, mesh), part.quantity)

    for rod in tg.pushrods:
        stock = asm.project.materials[rod.material]
        d = stock.diameter if isinstance(stock, RodMaterial) else 2.0
        cyl = trimesh.creation.cylinder(
            radius=d / 2, segment=np.vstack([rod.start, rod.end]), sections=12
        )
        out.append(Body(rod.id, rod.id, "pushrod", "tail", rod.material, cyl, collide=False))
    return out


# ------------------------------------------------------------- крило foam_wrap


def _cell_mesh(outer: list[Array], inner: list[Array]) -> trimesh.Trimesh:
    """Замкнене тіло шару між зовнішніми й внутрішніми кривими на кількох станціях.

    Параметричний простір (i — уздовж кривої, j — станція, w — зовні/всередині), грані
    орієнтовані як у кубів; знак об'єму виправляє можливу інверсію."""
    ns, n = len(outer), len(outer[0])
    verts = np.vstack([*outer, *inner])

    def v(i: int, j: int, w: int) -> int:
        return w * ns * n + j * n + i

    f = []
    for j in range(ns - 1):
        k = j + 1
        for i in range(n - 1):
            m = i + 1
            f += [[v(i, j, 0), v(i, k, 0), v(m, k, 0)], [v(i, j, 0), v(m, k, 0), v(m, j, 0)]]
            f += [[v(i, j, 1), v(m, k, 1), v(i, k, 1)], [v(i, j, 1), v(m, j, 1), v(m, k, 1)]]
        for i, sgn in ((0, 1), (n - 1, -1)):  # торці вздовж ЗК низу й верху
            q = [v(i, j, 0), v(i, k, 0), v(i, k, 1), v(i, j, 1)]
            f += (
                [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                if sgn > 0
                else [[q[0], q[2], q[1]], [q[0], q[3], q[2]]]
            )
    for j, sgn in ((0, 1), (ns - 1, -1)):  # торці на кінцевих станціях
        for i in range(n - 1):
            m = i + 1
            q = [v(i, j, 0), v(m, j, 0), v(m, j, 1), v(i, j, 1)]
            f += (
                [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                if sgn > 0
                else [[q[0], q[2], q[1]], [q[0], q[3], q[2]]]
            )
    mesh = trimesh.Trimesh(verts, np.array(f), process=False)
    # узгодити орієнтацію граней (торці) і напрям нормалей назовні
    trimesh.repair.fix_winding(mesh)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _wrap_inner(st, uw: Array, t: float) -> Array:  # noqa: ANN001 — RibStation
    """Внутрішня поверхня обгортальної обшивки: на t всередину по нормалі, але не далі за
    середину профілю (біля ЗК обшивки сходяться — і в моделі торкаються, а не перетинаються).

    Перед найтовщим місцем профілю — найближча точка контуру, зменшеного на t (як тіло
    нервюри): там, де радіус кривини більший за t, це та сама точка, що й по нормалі, а в
    носку (радіус менший за товщину листа) нормалі перехрещуються — внутрішня поверхня
    сходиться в кут, і обшивка лишається товщиною t, а не сходить нанівець."""
    d = np.gradient(uw, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None]
    n_out = np.column_stack([-d[:, 1], d[:, 0]])  # обхід ЗК низ → носок → ЗК верх — за годинниковою
    af, c = st.airfoil, st.chord
    half = (
        0.5
        * (np.interp(uw[:, 0] / c, af.x, af.upper) - np.interp(uw[:, 0] / c, af.x, af.lower))
        * c
        * st.v_scale
    )
    # мінімум 0.05 мм: тіло нульової товщини біля ЗК — некоректна сітка для булевих операцій
    depth = np.minimum(t, np.maximum(half - 0.01, 0.05))
    out = uw - n_out * depth[:, None]
    shrunk = Polygon(uw).buffer(0).buffer(-t)
    if isinstance(shrunk, Polygon) and not shrunk.is_empty:
        ring = shrunk.exterior
        x_thick = float(uw[int(np.argmax(half)), 0])
        for i in np.flatnonzero(uw[:, 0] < x_thick):
            q = ring.interpolate(ring.project(Point(uw[i])))
            out[i] = (q.x, q.y)
    return out


def _tab_slot_boxes(asm: Assembly, sts: list) -> list[trimesh.Trimesh]:
    """Бруски пазів під виступи проміжних нервюр панелі й відкритих вирізів під виступи
    торцевих нервюр стику (система крила)."""
    from ..parts2d.foam_ribs import side_range, tab_mid, tab_ranges, tab_sides

    project, wing = asm.project, asm.wing
    wm = project.spec.wing.materials
    skin = project.materials[wm.skin]
    assert isinstance(skin, SheetMaterial)
    cl = skin.laser.fit_clearance
    out = []

    def halves(st, r, origin, e_n, e3, depth_ext, shift):  # noqa: ANN001, ANN202
        """Верхній (``r``) і нижній (коротший) бруски по обидва боки середини профілю."""
        mid, h = tab_mid(st, r), st.chord
        for lower in tab_sides(project):
            dv = -0.5 * h if lower else 0.5 * h
            q = side_range(project, r, lower)
            tf = np.eye(4)
            tf[:3, 0], tf[:3, 1], tf[:3, 2] = _E_X, e_n, e3
            tf[:3, 3] = origin + 0.5 * (q[0] + q[1]) * _E_X + (mid + dv) * e_n + shift
            out.append(trimesh.creation.box(extents=(q[1] - q[0] + cl, h, depth_ext), transform=tf))

    for st in sts[1:-1]:
        rib = project.materials[wm.heavy_rib if st.heavy else wm.rib]
        assert isinstance(rib, SheetMaterial)
        w = rib.thickness.measured + cl
        n = np.cross(_E_X, st.e_n)
        for r in tab_ranges(project, wing, st):
            halves(st, r, st.origin, st.e_n, n, w, 0.0)
    # торцеві нервюри стику: відкритий виріз від площини стику до внутрішньої грані нервюри
    pan = next(p for p in wing.panels if p.y0 - 1e-9 <= sts[1].y <= p.y1 + 1e-9)
    rib = project.materials[wm.heavy_rib]
    assert isinstance(rib, SheetMaterial)
    for st, e_in in ((sts[0], pan.e_s), (sts[-1], -pan.e_s)):
        if not is_joint_rib(st):
            continue
        depth = joint_setback(project, wing, st) + rib.thickness.measured + cl
        for r in tab_ranges(project, wing, st):
            lo = -5.0  # за площину стику — виріз відкритий
            halves(st, r, st.origin, pan.e_n, e_in, depth - lo, 0.5 * (lo + depth) * e_in)
    return out


def _web_slot_boxes(asm: Assembly, panel: int) -> list[trimesh.Trimesh]:
    """Бруски пазів під виступи стінки лонжерона на панелі (права половина)."""
    from ..parts2d.foam_ribs import tab_sides
    from ..parts2d.spar_web import surface_w, tab_span, web_point, web_tabs

    project, wing = asm.project, asm.wing
    wm = project.spec.wing.materials
    skin = project.materials[wm.skin]
    web = project.materials[wm.spar_web]
    assert isinstance(skin, SheetMaterial) and isinstance(web, SheetMaterial)
    cl = skin.laser.fit_clearance
    p = wing.panels[panel]
    out = []
    for tab in web_tabs(project, wing):
        if tab.panel != panel:
            continue
        mid = 0.5 * sum(surface_w(wing, panel, 0.5 * (tab.t0 + tab.t1)))
        h = p.chord0  # з запасом за поверхню
        # нижній коротший — по обидва боки середини профілю; верхній — якщо upper_tabs
        for lower in tab_sides(project):
            t0, t1 = tab_span(project, wing, tab, lower)
            tf = np.eye(4)
            tf[:3, 0], tf[:3, 1], tf[:3, 2] = _E_X, p.e_s, p.e_n
            tf[:3, 3] = web_point(wing, panel, 0.5 * (t0 + t1), mid + (-0.5 if lower else 0.5) * h)
            ext = (web.thickness.measured + cl, (t1 - t0) * p.length + cl, h)
            out.append(trimesh.creation.box(extents=ext, transform=tf))
    return out


def _foam_wing_bodies(asm: Assembly) -> list[Body]:
    from ..parts2d.wrap_skin import panel_stations, to_3d_physical, wrap_curve_2d

    out: list[Body] = []
    w2m = _wing_to_model(asm)
    project, wing = asm.project, asm.wing
    stations = {s.id: s for s in wing.stations}
    for part in asm.ribs:
        st = stations[part.id[:5]]
        t = _thickness(asm, part)
        if is_joint_rib(st):
            # торцеві нервюри стику (modular-wing): кожна перпендикулярна своїй панелі й
            # відсунута від площини стику на joint_setback — між парою клин з клеєм
            sb = joint_setback(project, wing, st)
            sides = joint_rib_sides(wing, st)
            for (e_n, e_in, _m), suffix in zip(
                sides, ("a", "b") if len(sides) == 2 else ("",), strict=True
            ):

                def mapping(v: Array, st=st, e_n=e_n, e_in=e_in, sb=sb) -> Array:  # noqa: ANN001
                    return st.origin + v[:, :1] * _E_X + v[:, 1:2] * e_n + (sb + v[:, 2:3]) * e_in

                mesh = _extrude(part, t, mapping)
                mesh.apply_transform(w2m)
                out += _pair(
                    Body(part.id + suffix, part.id, "rib", "wing", part.material, mesh),
                    part.quantity // len(sides),
                )
            continue
        n = np.cross(_E_X, st.e_n)  # усередину крила (до кореня) для правої половини
        # кінцева нервюра — усередині обшивки: її зовнішня грань на краю обшивки (площині
        # станції), а не середина (інакше половина товщини виступала б назовні)
        # подвійна коренева: права — від площини кореня назовні, ліва — її дзеркало
        shift = 0.0 if st.kind is StationKind.tip else t / 2

        def mapping(v: Array, st=st, n=n, shift=shift) -> Array:  # noqa: ANN001
            return st.origin + v[:, :1] * _E_X + v[:, 1:2] * st.e_n + (v[:, 2:3] - shift) * n

        mesh = _extrude(part, t, mapping)
        mesh.apply_transform(w2m)
        out += _pair(Body(part.id, part.id, "rib", "wing", part.material, mesh), part.quantity)

    skin = project.materials[project.spec.wing.materials.skin]
    assert isinstance(skin, SheetMaterial)
    t = skin.thickness.measured
    for p in wing.panels:
        sts = panel_stations(wing, p.index)
        outer, inner = [], []
        for st in sts:
            uw = wrap_curve_2d(st, te_trim=0.5)
            outer.append(to_3d_physical(st, uw))
            inner.append(to_3d_physical(st, _wrap_inner(st, uw, t)))
        mesh = _cell_mesh(outer, inner)
        cuts = _tab_slot_boxes(asm, sts) + _web_slot_boxes(asm, p.index)
        if cuts:
            # наскрізні пази під виступи нервюр (задача 10)
            mesh = trimesh.boolean.difference([mesh, *cuts], engine="manifold")
        mesh.apply_transform(w2m)
        pid = f"W{p.index + 1}-SKIN"
        right = Body(pid + "-R", pid + "-R", "sheeting", "wing", skin.id, mesh)
        left_mesh = mesh.copy()
        left_mesh.apply_transform(MIRROR)
        out += [right, Body(pid + "-L", pid + "-L", "sheeting", "wing", skin.id, left_mesh)]

    def x_spar(y: Array) -> Array:
        # кінці стінки заходять у кінцеві нервюри трохи за розмах — X як на законцівці
        ay = np.minimum(np.abs(y), wing.half_span)
        xs = np.empty_like(ay)
        for pp in wing.panels:
            msk = (ay >= pp.y0 - 1e-9) & (ay <= pp.y1 + 1e-9)
            tt = (ay[msk] - pp.y0) / (pp.y1 - pp.y0)
            xs[msk] = (
                (1 - tt) * pp.x_le0
                + tt * pp.x_le1
                + wing.spar_position * ((1 - tt) * pp.chord0 + tt * pp.chord1)
            )
        return xs

    def web_body(part: Part2D, bid: str, kind: str, offset: float) -> Body:
        """Деталь у площині стінки: товщина від x_spar + offset."""
        t_web = _thickness(asm, part)

        def mapping(v: Array, t_web=t_web) -> Array:  # noqa: ANN001
            return np.column_stack([x_spar(v[:, 0]) + offset + v[:, 2], v[:, 0], v[:, 1]])

        mesh = _extrude(part, t_web, mapping, bent=True)
        mesh.apply_transform(w2m)
        return Body(bid, part.id, kind, "wing", part.material, mesh)

    for part in asm.sheeting:
        t_web = _thickness(asm, part)
        if "-WEB-" in part.id:
            out.append(web_body(part, part.id, "web", -t_web / 2))
        elif part.id.startswith("W-KEY"):
            # ключ стику — два склеєні шари, разом симетрично лінії лонжерона; кореневий —
            # один на обидві половини, ключ зламу — на кожну половину (дзеркальна пара)
            layers = [
                web_body(part, part.id + "a", "key", -t_web),
                web_body(part, part.id + "b", "key", 0.0),
            ]
            for b in layers:
                out += [b] if part.id == "W-KEY0" else _pair(b, 2)
    return out


def build_bodies(asm: Assembly) -> list[Body]:
    return _wing_bodies(asm) + _fuselage_bodies(asm) + _tail_bodies(asm)
