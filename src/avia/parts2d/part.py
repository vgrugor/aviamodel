"""Плоска деталь (Part2D) і компенсація пропилу.

Геометрія деталі завжди номінальна (як має вийти після різу). Компенсація kerf
застосовується лише на виході до DXF (ADR-0007): буфер +kerf/2 розширює зовнішній
контур і водночас звужує всі отвори й пази на kerf/2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from shapely import affinity
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

Polyline = NDArray[np.float64]

KERF_QUAD_SEGS = 8
"""Сегментів на чверть кола при заокругленні опуклих кутів траєкторії."""


@dataclass(frozen=True)
class Part2D:
    id: str
    material: str
    """id матеріалу з materials.yaml."""
    outline: Polygon
    """Номінальний контур у системі деталі, мм; отвори — interiors."""
    engrave: tuple[Polyline, ...] = ()
    """Відкриті ламані для гравіювання."""
    grain_deg: float | None = 0.0
    """Потрібний напрямок волокон у системі деталі (0 — уздовж X); None — байдуже."""
    warnings: tuple[str, ...] = field(default=())
    quantity: int = 1
    """Скільки однакових деталей вирізати."""
    mirrored_pair: bool = False
    """Половину копій вирізати дзеркальними (ліва/права деталь зі скотчем з одного боку
    листа: перевернути вирізану деталь не можна)."""
    cut_zones: tuple[tuple[float, float], ...] = ()
    """Де краще розрізати деталь, довшу за лист: проміжки X у системі деталі. Розріз
    іде поперек X; поза зонами — лише якщо в них не вийде вкластися в лист."""

    def __post_init__(self) -> None:
        if not self.outline.is_valid or self.outline.is_empty:
            raise ValueError(f"деталь {self.id}: некоректний контур")

    def cut_outline(self, kerf: float) -> Polygon:
        """Траєкторія лазера: номінальний контур, компенсований на kerf/2."""
        if kerf == 0:
            return self.outline
        geom = self.outline.buffer(kerf / 2, join_style="round", quad_segs=KERF_QUAD_SEGS)
        return _single_polygon(geom, self.id)

    def transformed(self, dx: float = 0.0, dy: float = 0.0, rotate_deg: float = 0.0) -> Part2D:
        """Поворот навколо початку координат деталі, потім зсув."""

        def tf(g: BaseGeometry) -> BaseGeometry:
            if rotate_deg:
                g = affinity.rotate(g, rotate_deg, origin=(0, 0))
            return affinity.translate(g, dx, dy)

        c, s = np.cos(np.radians(rotate_deg)), np.sin(np.radians(rotate_deg))
        rot = np.array([[c, -s], [s, c]])
        engrave = tuple(p @ rot.T + [dx, dy] for p in self.engrave)
        grain = None if self.grain_deg is None else (self.grain_deg + rotate_deg) % 180
        return Part2D(
            self.id,
            self.material,
            tf(self.outline),
            engrave,
            grain,
            self.warnings,
            self.quantity,
            self.mirrored_pair,
        )

    def right(self) -> Part2D:
        """Права копія дзеркальної пари з написом ``…-R`` — щоб її не сплутати з ``…-L``.
        Як і в ``mirrored``, інше гравіювання не переноситься: на кожній частині лише назва."""
        from .label import fit_label

        return Part2D(
            self.id + "-R",
            self.material,
            self.outline,
            fit_label(self.id + "-R", self.outline, 3.0),
            self.grain_deg,
            self.warnings,
            self.quantity,
        )

    def mirrored(self) -> Part2D:
        """Дзеркальна копія (x → −x) з новим написом ``…-L`` (дзеркальний текст не читається)."""
        from .label import fit_label

        poly = affinity.scale(self.outline, -1.0, 1.0, origin=(0, 0))
        # гравіювання не дзеркалимо (текст читався б навпаки) — лише новий напис
        lines: tuple = ()
        label = fit_label(self.id + "-L", poly, 3.0)
        grain = None if self.grain_deg is None else (-self.grain_deg) % 180
        return Part2D(
            self.id + "-L",
            self.material,
            poly,
            (*lines, *label),
            grain,
            self.warnings,
            self.quantity,
        )


def drop_slivers(geom: BaseGeometry, eps: float = 0.01) -> BaseGeometry:
    """Прибрати смужки й шпилі вужчі за 2·eps (морфологічне відкриття з гострими кутами).

    Проріз, що збігся з торцем деталі, лишає перемичку нульової ширини: контур формально
    коректний, але після зсуву/повороту (округлення) самоперетинається."""
    return geom.buffer(-eps, join_style="mitre").buffer(eps, join_style="mitre")


def _single_polygon(geom: BaseGeometry, part_id: str) -> Polygon:
    if isinstance(geom, Polygon):
        return geom
    raise ValueError(f"деталь {part_id}: після компенсації пропилу контур розпався")
