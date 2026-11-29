"""Міцність кріплення паличок під гумки крила (dowel-reinforcement/02).

Гумки, що тримають крило, тягнуть паличку вгору; натяг ``fuselage.band_tension`` (сумарно
на паличку) ділиться порівну на два борти й множиться на ``structure.safety_factor``.

Кожен шар біля отвору — борт, дублер, накладка F-DWL — несе за своїм матеріалом:

- зминання паличкою: d · t · σ_стиск;
- виривання до верхнього краю борту: зріз двох смужок 2 · e · t · τ_зсув
  (e — від краю отвору до верхнього краю борту).

Скотч навколо отвору в розрахунок не входить — це запас. Міцності XPS довідкові
(уточнює тест балки), тож оцінка наближена.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import Project
from ..config.models import SheetMaterial
from ..geometry import FuselageGeometry
from ..parts2d import Part2D

G_TO_N = 9.80665e-3


@dataclass(frozen=True)
class DowelCheck:
    x: float
    z: float
    layers: tuple[tuple[str, float], ...]
    """(матеріал, товщина, мм) — борт, дублер, накладка."""
    edge: float
    """Від краю отвору до верхнього краю борту, мм."""
    force: float
    """Сила на один борт з коефіцієнтом безпеки, Н."""
    bearing: float
    """Несуча здатність на зминання, Н."""
    tearout: float
    """Несуча здатність на виривання до верхнього краю, Н."""

    @property
    def thickness(self) -> float:
        return sum(t for _, t in self.layers)

    @property
    def margin_bearing(self) -> float:
        return self.bearing / self.force - 1 if self.force > 0 else float("inf")

    @property
    def margin_tearout(self) -> float:
        return self.tearout / self.force - 1 if self.force > 0 else float("inf")

    @property
    def margin(self) -> float:
        return min(self.margin_bearing, self.margin_tearout)


def check_dowels(project: Project, fg: FuselageGeometry, parts: list[Part2D]) -> list[DowelCheck]:
    fs, st = project.settings.fuselage, project.settings.structure
    fm = project.spec.fuselage.materials
    d = fs.dowel_diameter
    force = 0.5 * fs.band_tension * st.safety_factor
    by_id = {p.id: p for p in parts}
    out = []
    for k, (x, z) in enumerate(fg.dowels, start=1):
        layers = [(fm.side, fg.side_t)]
        if x <= fg.doubler_x_end + 1e-9:
            layers.append((fm.doubler, fg.doubler_t))
        pad = by_id.get(f"F-DWL{k}")
        if pad is not None:
            m = project.materials[pad.material]
            assert isinstance(m, SheetMaterial)
            layers.append((pad.material, m.thickness.measured))
        edge = max(0.0, float(fg.top_edge(x)) - z - d / 2)
        bearing = tearout = 0.0
        for mid, t in layers:
            kind = project.materials[mid].kind.value
            bearing += d * t * st.compressive_strength.get(kind, 0.0)
            tearout += 2 * edge * t * st.shear_strength.get(kind, 0.0)
        out.append(DowelCheck(x, z, tuple(layers), edge, force, bearing, tearout))
    return out


def dowel_warnings(checks: list[DowelCheck], band_tension: float) -> list[str]:
    out = []
    for c in checks:
        if c.margin < 0:
            weak = "зминання" if c.margin_bearing < c.margin_tearout else "виривання до краю"
            out.append(
                f"паличка під гумки x={c.x:.0f} мм: запас {c.margin:+.0%} ({weak}) при натягу "
                f"{band_tension:g} Н — товща накладка, менше гумок або опустіть отвір "
                "(fuselage.dowel_drop); скотч навколо отвору додасть запасу"
            )
    return out
