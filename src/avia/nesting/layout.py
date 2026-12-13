"""Розкладка деталей на листах (MVP: прямокутна упаковка за габаритами, rectpack).

- Деталі групуються за матеріалом (матеріал = товщина).
- Кожна копія (quantity) — окремий прямокутник: габарит компенсованого контуру
  (з пропилом) плюс ``part_spacing``.
- Деталь спершу повертається під волокна листа (``grain_rotation``). На листі з
  волокнами додаткові повороти заборонені (180° габарит не змінює), на листі без
  волокон (фанера) rectpack може повернути на 90°.
- Лист, довший за поле лазера, ріжеться за кілька заходів: зона ``a`` — перші
  ``bed.x`` мм, потім лист зсувається, зона ``b`` — решта (і т.д.). Кожна зона — окремий
  DXF; фізичних листів рахується менше, ніж зон.
- Робоча зона мінус ``sheet_margin`` з кожного боку.

True-shape nesting (вкладання нервюр одна в одну) — пізніше (дорожня карта, фаза 7).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from rectpack import MaxRectsBssf, PackingBin, newPacker

from ..config import Project
from ..config.models import SheetMaterial
from ..parts2d import Part2D
from . import grain_rotation

SCALE = 10
"""rectpack працює з цілими: 0.1 мм."""


@dataclass(frozen=True, eq=False)
class Sheet:
    material: str
    index: int
    """Номер фізичного листа матеріалу."""
    segment: str
    """Зона листа для заходу лазера: "" (весь лист у полі) або "a", "b", …"""
    offset: float
    """Де по довжині листа починається ця зона, мм."""
    width: float
    height: float
    parts: tuple[Part2D, ...]
    """Розміщені деталі в системі листа (кожна копія окремо)."""
    kerf: float
    group: str = ""
    """Група складання (W1-R, T, F…) або "" — без групування."""

    @property
    def blank(self) -> tuple[float, float]:
        """Розмір заготовки, мм: деталі розкладено від кута зони з відступом — заготовка
        охоплює їх із таким самим відступом з протилежного боку (щоб підібрати обрізок)."""
        if not self.parts:
            return 0.0, 0.0
        bounds = [p.cut_outline(self.kerf).bounds for p in self.parts]
        x0, y0 = min(b[0] for b in bounds), min(b[1] for b in bounds)
        x1, y1 = max(b[2] for b in bounds), max(b[3] for b in bounds)
        return min(self.width, x1 + max(x0, 0.0)), min(self.height, y1 + max(y0, 0.0))

    @property
    def used_area(self) -> float:
        return sum(p.outline.area for p in self.parts)

    @property
    def utilization(self) -> float:
        return self.used_area / (self.width * self.height)

    @property
    def name(self) -> str:
        base = f"{self.material}-{self.index:02d}{self.segment}"
        return f"{self.group}-{base}" if self.group else base


def _ceil(v: float) -> int:
    """Розміри деталей — з округленням угору."""
    return int(math.ceil(v * SCALE - 1e-9))


def _floor(v: float) -> int:
    """Розміри зон — униз, щоб деталь ніколи не вийшла за край."""
    return int(math.floor(v * SCALE + 1e-9))


def nest(project: Project, parts: list[Part2D], group: str = "") -> list[Sheet]:
    """Розкладка деталей на листи за матеріалом; ``group`` — група складання (власні листи й
    нумерація)."""
    ns = project.settings.nesting
    bed = project.spec.laser.bed
    by_material: dict[str, list[Part2D]] = {}
    for p in parts:
        by_material.setdefault(p.material, []).append(p)

    sheets: list[Sheet] = []
    for mid in sorted(by_material):
        m = project.materials[mid]
        assert isinstance(m, SheetMaterial)
        h = min(m.size.width, bed.y)
        # зони листа вздовж довжини, кожна ≤ поля лазера
        segments: list[tuple[float, float]] = []
        pos = 0.0
        while m.size.length - pos > 2 * ns.sheet_margin + 1:
            seg = min(bed.x, m.size.length - pos)
            segments.append((pos, seg))
            pos += seg
        w = segments[0][1]
        inner_w, inner_h = w - 2 * ns.sheet_margin, h - 2 * ns.sheet_margin
        free_rotation = m.grain == "none"
        packer = newPacker(pack_algo=MaxRectsBssf, bin_algo=PackingBin.BFF, rotation=free_rotation)
        bins: list[tuple[int, str, float, float]] = []  # (лист, зона, зсув, довжина)
        for sheet_no in range(1, 200):
            for k, (off, seg) in enumerate(segments):
                letter = "" if len(segments) == 1 else chr(ord("a") + k)
                packer.add_bin(_floor(seg - 2 * ns.sheet_margin), _floor(inner_h), bid=len(bins))
                bins.append((sheet_no, letter, off, seg))

        prepared: dict[int, tuple[Part2D, tuple[float, float, float, float]]] = {}
        rid = 0
        for part in by_material[mid]:
            # дзеркальна пара: обидві копії з явним боком (…-R / …-L)
            base = (part.right() if part.mirrored_pair else part).transformed(
                rotate_deg=grain_rotation(part, m)
            )
            bounds = base.cut_outline(m.laser.kerf).bounds
            bw = bounds[2] - bounds[0] + ns.part_spacing
            bh = bounds[3] - bounds[1] + ns.part_spacing
            if (bw > inner_w + 1e-9 or bh > inner_h + 1e-9) and not (
                free_rotation and bh <= inner_w and bw <= inner_h
            ):
                raise ValueError(
                    f"{part.id}: {bw:.0f}×{bh:.0f} мм не вміщується в робочу зону "
                    f"{inner_w:.0f}×{inner_h:.0f} мм ({mid}) — спершу split_for_sheet"
                )
            mirror = None
            if part.mirrored_pair:
                mirror = part.mirrored().transformed(rotate_deg=grain_rotation(part, m))
                mb = mirror.cut_outline(m.laser.kerf).bounds
                mirror = mirror.transformed(dx=bounds[0] - mb[0], dy=bounds[1] - mb[1])
            for k in range(part.quantity):
                use = mirror if (mirror is not None and k % 2 == 1) else base
                prepared[rid] = (use, use.cut_outline(m.laser.kerf).bounds)
                packer.add_rect(_ceil(bw), _ceil(bh), rid)
                rid += 1
        packer.pack()

        placed: dict[int, list[Part2D]] = {}
        # індекс у rect_list() — серед використаних зон, а не доданих; тому bid
        triples = [(abin.bid, rect) for abin in packer for rect in abin]
        for b, rect in triples:
            x, y, rw, r = rect.x, rect.y, rect.width, rect.rid
            base, (minx, miny, maxx, maxy) = prepared[r]
            want_w = _ceil(maxx - minx + ns.part_spacing)
            rotated = free_rotation and rw != want_w
            piece = base
            if rotated:
                piece = base.transformed(rotate_deg=90.0)
                minx, miny, maxx, maxy = piece.cut_outline(m.laser.kerf).bounds
            dx = ns.sheet_margin + x / SCALE + ns.part_spacing / 2 - minx
            dy = ns.sheet_margin + y / SCALE + ns.part_spacing / 2 - miny
            moved = piece.transformed(dx=dx, dy=dy)
            placed.setdefault(b, []).append(
                Part2D(
                    moved.id,
                    moved.material,
                    moved.outline,
                    moved.engrave,
                    moved.grain_deg,
                    moved.warnings,
                    1,
                )
            )
        if len(triples) != rid:
            raise RuntimeError(f"{mid}: розкладено {len(triples)} з {rid} деталей")
        for b in sorted(placed):
            sheet_no, letter, off, seg = bins[b]
            sheets.append(
                Sheet(mid, sheet_no, letter, off, seg, h, tuple(placed[b]), m.laser.kerf, group)
            )
    return sheets
