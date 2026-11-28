"""Маса, ЦТ і балансування моделі."""

from __future__ import annotations

from ..config import Project
from ..geometry import FuselageGeometry, TailGeometry, WingGeometry
from ..parts2d import Part2D
from .balance import BalanceResult, balance
from .model import (
    MassItem,
    Placement,
    by_group,
    component_items,
    covering_and_glue,
    fuselage_items,
    tail_items,
    total,
    wing_items,
)


def mass_items(
    project: Project,
    wing: WingGeometry,
    ribs: list[Part2D],
    fg: FuselageGeometry,
    fus_parts: list[Part2D],
    tg: TailGeometry,
    tail_parts: list[Part2D],
    placement: Placement,
    sheeting: list[Part2D] | None = None,
) -> list[MassItem]:
    """Усі елементи маси моделі без баласту (рухомі компоненти — в центрах зон)."""
    wood = (
        wing_items(project, wing, ribs, placement, sheeting)
        + fuselage_items(project, fg, fus_parts)
        + tail_items(project, fg, tg, tail_parts)
    )
    extra = covering_and_glue(project, wing, fg, tg, fus_parts, wood, placement, sheeting)
    return wood + extra + component_items(project, fg, tg)


__all__ = [
    "BalanceResult",
    "MassItem",
    "Placement",
    "balance",
    "by_group",
    "mass_items",
    "total",
]
