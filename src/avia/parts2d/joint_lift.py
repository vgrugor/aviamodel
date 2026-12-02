"""Висота кінця крила при склеюванні модулів (modular-wing/04).

Стик склеюють так: внутрішня частина лежить нижньою поверхнею на столі, зовнішня піднята
під кутом V стику (кут задає ключ). Для контролю — висота від столу до нижньої поверхні
кінцевої нервюри піднятої частини, окремо на передній і задній кромці (профіль і крутка
дають різні числа). Корінь: лежить одна половина центроплана, піднята — інша; злам:
лежить внутрішня панель, піднята — зовнішня. Стик без кута не показується.

Стіл — площина, паралельна площині хорд лежачої панелі (нижня поверхня опукла — панель
на столі гойдається, «лежить рівно» = хорди горизонтальні), дотична до її нижньої
поверхні.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import StationKind, WingGeometry
from .wrap_skin import panel_stations, wrap_curve

MIRROR_Y = np.array([1.0, -1.0, 1.0])


@dataclass(frozen=True)
class JointLift:
    joint: str
    """Станція стику (W-R00 — корінь, W-R<k> — злам)."""
    key: str
    angle: float
    """Кут між панелями стику, градуси."""
    lying: str
    raised: str
    le: float
    """Висота нижньої поверхні на передній кромці кінцевої нервюри піднятої частини, мм."""
    te: float
    """Те саме на задній кромці, мм."""


def _surface(wing: WingGeometry, panel: int) -> np.ndarray:
    return np.vstack([wrap_curve(st) for st in panel_stations(wing, panel)])


def _table(points: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(точка, нормаль угору) площини столу: перпендикулярна ``up``, під найнижчою точкою."""
    k = int(np.argmin(points @ up))
    return points[k], up


def _edges(wing: WingGeometry, panel: int, mirror: bool) -> tuple[np.ndarray, np.ndarray]:
    """(передня, задня кромка) кінцевої нервюри панелі (зовнішній кінець)."""
    c = wrap_curve(panel_stations(wing, panel)[-1])
    if mirror:
        c = c * MIRROR_Y
    return c[int(np.argmin(c[:, 0]))], c[int(np.argmax(c[:, 0]))]


def joint_lifts(wing: WingGeometry) -> list[JointLift]:
    from .spar_web import key_id

    out = []
    for st in wing.stations:
        if st.kind is StationKind.root:
            p = wing.panels[0]
            angle = 2 * p.dihedral_deg
            lying, raised, mirror = 0, 0, True
            names = ("W1-R", "W1-L")
        elif st.kind is StationKind.brk:
            lying, raised, mirror = st.panel - 1, st.panel, False
            angle = wing.panels[raised].dihedral_deg - wing.panels[lying].dihedral_deg
            names = (f"W{lying + 1}-R", f"W{raised + 1}-R")
        else:
            continue
        if abs(angle) < 1e-6:
            continue
        p = wing.panels[lying]
        origin, n = _table(_surface(wing, lying), p.e_n)
        le, te = _edges(wing, raised, mirror)
        out.append(
            JointLift(
                st.id,
                key_id(st),
                float(angle),
                names[0],
                names[1],
                float(np.dot(le - origin, n)),
                float(np.dot(te - origin, n)),
            )
        )
    return out
