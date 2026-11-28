"""3D-геометрія моделі (номінальні розміри, без пропилу)."""

from .fuselage import Former, FormerKind, FuselageGeometry, Zone, build_fuselage
from .tail import ControlSurfaceGeom, Pushrod, TailGeometry, build_tail
from .wing import (
    DihedralBrace,
    PanelGeom,
    RibStation,
    StationKind,
    StripMember,
    StripRole,
    WingGeometry,
    build_wing,
)

__all__ = [
    "ControlSurfaceGeom",
    "Pushrod",
    "TailGeometry",
    "build_tail",
    "Former",
    "FormerKind",
    "FuselageGeometry",
    "Zone",
    "build_fuselage",
    "DihedralBrace",
    "PanelGeom",
    "RibStation",
    "StationKind",
    "StripMember",
    "StripRole",
    "WingGeometry",
    "build_wing",
]
