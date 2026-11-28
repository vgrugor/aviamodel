"""Розкладка деталей на листах.

Поки що лише розміщення однієї деталі (tracer bullet); повна розкладка — задача 15.
Система листа: X уздовж довжини листа, Y уздовж ширини.
"""

from __future__ import annotations

from ..config.models import LaserBed, SheetMaterial
from ..parts2d import Part2D


def usable_sheet(material: SheetMaterial, bed: LaserBed) -> tuple[float, float]:
    """Робоча зона: лист, обрізаний полем лазера (лист кладеться довжиною вздовж X поля)."""
    return min(material.size.length, bed.x), min(material.size.width, bed.y)


def grain_rotation(part: Part2D, material: SheetMaterial) -> float:
    """Поворот деталі, щоб її напрямок волокон збігся з волокнами листа."""
    if part.grain_deg is None or material.grain == "none":
        return 0.0
    sheet_grain = 0.0 if material.grain == "length" else 90.0
    return sheet_grain - part.grain_deg


def place_single(
    part: Part2D, material: SheetMaterial, bed: LaserBed, margin: float
) -> tuple[Part2D, tuple[float, float]]:
    """Розмістити одну деталь у лівому нижньому куті робочої зони."""
    w, h = usable_sheet(material, bed)
    rotated = part.transformed(rotate_deg=grain_rotation(part, material))
    kerf = material.laser.kerf
    minx, miny, maxx, maxy = rotated.cut_outline(kerf).bounds
    placed = rotated.transformed(dx=margin - minx, dy=margin - miny)
    if maxx - minx + 2 * margin > w or maxy - miny + 2 * margin > h:
        raise ValueError(
            f"деталь {part.id} ({maxx - minx:.1f}×{maxy - miny:.1f} мм) не вміщується "
            f"в робочу зону {w:g}×{h:g} мм листа {material.id}"
        )
    return placed, (w, h)


def stack_vertical(
    parts: list[Part2D], material: SheetMaterial, bed: LaserBed, margin: float, spacing: float
) -> tuple[list[Part2D], tuple[float, float]]:
    """Скласти кілька невеликих деталей стовпчиком від лівого нижнього кута."""
    w, h = usable_sheet(material, bed)
    kerf = material.laser.kerf
    placed: list[Part2D] = []
    y = margin
    for part in parts:
        rotated = part.transformed(rotate_deg=grain_rotation(part, material))
        minx, miny, maxx, maxy = rotated.cut_outline(kerf).bounds
        placed.append(rotated.transformed(dx=margin - minx, dy=y - miny))
        if maxx - minx + 2 * margin > w:
            raise ValueError(f"деталь {part.id} не вміщується в ширину робочої зони {w:g} мм")
        y += maxy - miny + spacing
    if y - spacing + margin > h:
        raise ValueError(f"деталі не вміщуються у висоту робочої зони {h:g} мм ({material.id})")
    return placed, (w, h)


from .split import split_for_sheet  # noqa: E402 — використовує функції вище

__all__ = ["grain_rotation", "place_single", "split_for_sheet", "stack_vertical", "usable_sheet"]
