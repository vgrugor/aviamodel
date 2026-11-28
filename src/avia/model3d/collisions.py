"""Колізії між 3D-тілами: глибина взаємного проникнення понад допуск.

Склеєні деталі торкаються; різні способи зміщення поверхонь (контур нервюри,
зменшений на товщину обшивки, і нормаль до обшивки) дають на дотику шар перетину
в соті частки міліметра. Міра — товщина зони перетину 2·V / A (A — її площа
поверхні): для тонкого шару це його товщина, для бруска a×b×c — не менше a/3.
Деталь, що заїхала в сусідню навіть на 1 мм, дає помітно більше за допуск.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from .bodies import Body

DEPTH_TOLERANCE = 0.3
"""мм: менше — дотик або неточність апроксимації. Найбільше на дотику в прикладі —
0.23 мм: на закрученому вусі пряма полиця й обшивка, що прилягає до нервюр, не
збігаються точно. Полиця, зсунута на 2 мм у тіло нервюри, дає 0.44 мм."""
MIN_VOLUME = 0.5
"""мм³: менше — чисельний шум."""


@dataclass(frozen=True)
class Collision:
    a: str
    b: str
    volume: float
    """мм³."""
    depth: float
    """мм, оцінка глибини проникнення."""


def _boxes_overlap(a: np.ndarray, b: np.ndarray, pad: float) -> bool:
    return bool(np.all(a[0] - pad <= b[1]) and np.all(b[0] - pad <= a[1]))


def find_collisions(
    bodies: list[Body],
    tolerance: float = DEPTH_TOLERANCE,
    failed: list[tuple[str, str]] | None = None,
) -> list[Collision]:
    """Колізії понад допуск. Пари, для яких перетин не вдалося порахувати (некоректна
    сітка), додаються в ``failed`` — їх не можна вважати перевіреними."""
    items = [b for b in bodies if b.collide]
    bounds = [b.mesh.bounds for b in items]
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if not _boxes_overlap(bounds[i], bounds[j], 0.01):
                continue
            try:
                inter = trimesh.boolean.intersection(
                    [items[i].mesh, items[j].mesh], engine="manifold"
                )
            except Exception:  # noqa: BLE001 — некоректна сітка
                if failed is not None:
                    failed.append((items[i].id, items[j].id))
                continue
            if inter.is_empty:
                continue
            vol = float(abs(inter.volume))
            if vol < MIN_VOLUME:
                continue
            depth = 2 * vol / float(inter.area)
            if depth > tolerance:
                out.append(Collision(items[i].id, items[j].id, vol, depth))
    return out
