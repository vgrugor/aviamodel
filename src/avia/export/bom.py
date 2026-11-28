"""Специфікація: деталі по листах, cut-list рейок і прутків, компоненти → CSV."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..config import Project
from ..config.models import RodMaterial, StripMaterial
from ..geometry import TailGeometry, WingGeometry
from ..nesting.layout import Sheet

SAW_ALLOWANCE = 2.0
"""Запас на різ і торцювання кожного відрізка рейки, мм."""


@dataclass(frozen=True)
class CutItem:
    id: str
    material: str
    length: float
    quantity: int


def cut_list(wing: WingGeometry, tail: TailGeometry) -> list[CutItem]:
    items = [CutItem(m.id, m.material, m.length, m.quantity) for m in wing.members]
    items += [CutItem(r.id, r.material, r.length, 1) for r in tail.pushrods]
    return items


def stock_plan(project: Project, items: list[CutItem]) -> dict[str, list[list[str]]]:
    """Розкрій рейок: First-Fit Decreasing у заготовки довжини ``length`` з materials."""
    plan: dict[str, list[list[str]]] = {}
    by_mat: dict[str, list[tuple[float, str]]] = {}
    for it in items:
        for k in range(it.quantity):
            by_mat.setdefault(it.material, []).append(
                (it.length + SAW_ALLOWANCE, f"{it.id}#{k + 1}")
            )
    for mid, pieces in by_mat.items():
        m = project.materials[mid]
        stock = m.length if isinstance(m, StripMaterial | RodMaterial) else float("inf")
        bars: list[tuple[float, list[str]]] = []
        for length, pid in sorted(pieces, reverse=True):
            if length > stock:
                bars.append((0.0, [pid + " (довше за заготовку — потрібен стик)"]))
                continue
            for i, (free, names) in enumerate(bars):
                if free >= length:
                    bars[i] = (free - length, [*names, pid])
                    break
            else:
                bars.append((stock - length, [pid]))
        plan[mid] = [names for _, names in bars]
    return plan


def write_bom(path: Path, project: Project, sheets: list[Sheet], items: list[CutItem]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    plan = stock_plan(project, items)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["розділ", "позиція", "матеріал", "кількість", "розмір, мм", "примітка"])
        sheet_count = Counter(mid for mid, _ in {(s.material, s.index) for s in sheets})
        for mid, n in sorted(sheet_count.items()):
            m = project.materials[mid]
            size = getattr(m, "size", None)
            w.writerow(
                [
                    "листи",
                    mid,
                    m.name or mid,
                    n,
                    f"{size.length:g}×{size.width:g}" if size else "",
                    "",
                ]
            )
        parts: Counter[tuple[str, str]] = Counter()
        where: dict[str, set[str]] = {}
        for s in sheets:
            for p in s.parts:
                parts[(p.id, p.material)] += 1
                where.setdefault(p.id, set()).add(s.name)
        for (pid, mid), n in sorted(parts.items()):
            w.writerow(["деталі", pid, mid, n, "", ", ".join(sorted(where[pid]))])
        for it in items:
            w.writerow(["рейки", it.id, it.material, it.quantity, f"{it.length:.0f}", ""])
        for mid, bars in sorted(plan.items()):
            m = project.materials[mid]
            w.writerow(
                ["заготовки", mid, m.name or mid, len(bars), f"{getattr(m, 'length', 0):g}", ""]
            )
        refs = project.spec.components
        comps = Counter(
            c
            for c in (
                *refs.servos,
                refs.receiver,
                refs.battery,
                refs.horn,
                refs.horn,
                refs.servo_tray,
            )
            if c
        )
        for cid, n in sorted(comps.items()):
            c = project.components[cid]
            w.writerow(["компоненти", cid, c.name or cid, n, "", f"{c.mass:g} г"])
    return path
