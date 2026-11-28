"""Аеродинаміка: інтерфейс AeroModel і аналітична реалізація (ADR-0003)."""

from .analytical import AnalyticalAero, tail_downwash_gradient
from .lifting_line import LiftingLine, downwash_per_alpha
from .model import (
    AeroModel,
    AeroResult,
    AircraftAero,
    Conditions,
    Fin,
    LiftingSurface,
    Planform,
    SectionAero,
    Station,
    conditions_from,
)
from .planform import planform

__all__ = [
    "AeroModel",
    "AeroResult",
    "AircraftAero",
    "AnalyticalAero",
    "Conditions",
    "Fin",
    "LiftingLine",
    "LiftingSurface",
    "Planform",
    "SectionAero",
    "Station",
    "conditions_from",
    "downwash_per_alpha",
    "planform",
    "tail_downwash_gradient",
]
