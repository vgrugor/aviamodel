"""Плоскі деталі: контури, пази, компенсація пропилу, написи."""

from .comb import make_comb, make_tab_sample
from .font import text_strokes, text_width
from .fuselage import build_fuselage_parts
from .part import Part2D
from .rib import make_rib, rib_outline
from .sheeting import build_sheeting_parts
from .tail import build_tail_parts
from .wing_ribs import build_rib_parts, thin_web_warnings

__all__ = [
    "Part2D",
    "build_fuselage_parts",
    "build_rib_parts",
    "build_sheeting_parts",
    "build_tail_parts",
    "thin_web_warnings",
    "make_comb",
    "make_tab_sample",
    "make_rib",
    "rib_outline",
    "text_strokes",
    "text_width",
]
