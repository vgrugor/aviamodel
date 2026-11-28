"""Балансування ЦТ: спершу рухомі компоненти в межах зон, потім носовий баласт.

ЦТ лінійно залежить від положення кожного рухомого компонента, тож потрібне
положення знаходиться прямо, з обмеженням межами зони. Порядок — від найважчого.
Баласт ставиться в центр відсіку баласту: m_b = M·(x_цт − x_ціль) / (x_ціль − x_б).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..geometry import FuselageGeometry
from .model import MassItem, total


@dataclass(frozen=True)
class BalanceResult:
    items: tuple[MassItem, ...]
    """Усі елементи з остаточними положеннями й баластом."""
    mass: float
    cg: np.ndarray
    target_x: float
    ballast: float
    positions: dict[str, float]
    """X рухомих компонентів після балансування."""
    warnings: tuple[str, ...]


def balance(
    items: list[MassItem], fg: FuselageGeometry, target_x: float, tolerance: float = 0.5
) -> BalanceResult:
    zones = {z.kind: z for z in fg.zones}
    items = list(items)
    warnings: list[str] = []
    movable = sorted((i for i in items if i.movable), key=lambda i: -i.mass)

    for item in movable:
        m, cg = total(items)
        if abs(cg[0] - target_x) <= tolerance:
            break
        z = zones[item.zone]
        lo, hi = z.x0 + item.length / 2, z.x1 - item.length / 2
        if lo > hi:
            warnings.append(f"{item.id}: довжина {item.length:g} мм більша за зону {item.zone}")
            lo = hi = 0.5 * (z.x0 + z.x1)
        # x_нове: m·target = m·cg − mᵢ·xᵢ + mᵢ·x_нове
        x_new = item.cg[0] + m * (target_x - cg[0]) / item.mass
        x_new = float(np.clip(x_new, lo, hi))
        idx = items.index(item)
        items[idx] = replace(item, cg=(x_new, item.cg[1], item.cg[2]))

    m, cg = total(items)
    ballast = 0.0
    if cg[0] > target_x + tolerance:
        zb = zones["ballast"]
        xb = 0.5 * (zb.x0 + zb.x1)
        if xb >= target_x:
            warnings.append("відсік баласту не попереду цільового ЦТ — баласт не допоможе")
        else:
            ballast = m * (cg[0] - target_x) / (target_x - xb)
            zc = 0.5 * (float(fg.bottom(xb)) + float(fg.top_edge(xb)))
            items.append(MassItem("BALLAST", "ballast", ballast, (xb, 0.0, zc)))
    elif cg[0] < target_x - tolerance:
        warnings.append(
            f"ЦТ ({cg[0]:.1f} мм) попереду цілі ({target_x:.1f} мм) навіть з рухомими "
            "компонентами в крайньому задньому положенні — модель перевантажена на ніс"
        )
    m, cg = total(items)
    positions = {i.id: i.cg[0] for i in items if i.movable}
    return BalanceResult(tuple(items), m, cg, target_x, ballast, positions, tuple(warnings))
