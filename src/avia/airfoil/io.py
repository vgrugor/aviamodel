"""Читання .dat у форматах Selig і Lednicer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import Airfoil, AirfoilError


def _numbers(line: str) -> list[float] | None:
    parts = line.replace(",", " ").split()
    if len(parts) != 2:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def parse_dat(text: str, name: str) -> Airfoil:
    """Розпізнає формат автоматично.

    Selig: заголовок, далі один контур ЗК → верх → ПК → низ → ЗК.
    Lednicer: заголовок, рядок з кількістю точок верху й низу, далі верх ПК → ЗК
    і низ ПК → ЗК окремими блоками.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    rows = [(i, _numbers(ln)) for i, ln in enumerate(lines)]
    numeric = [(i, v) for i, v in rows if v is not None]
    if not numeric:
        raise AirfoilError(f"{name}: не знайдено координат")

    first_i, first = numeric[0]
    if first[0] > 1.5 and first[1] > 1.5:
        n_up, n_low = int(first[0]), int(first[1])
        pts = [v for _, v in numeric[1:]]
        if len(pts) != n_up + n_low:
            raise AirfoilError(
                f"{name}: Lednicer заявляє {n_up}+{n_low} точок, знайдено {len(pts)}"
            )
        upper = np.array(pts[:n_up])
        lower = np.array(pts[n_up:])
        loop = np.vstack([upper[::-1], lower[1:]])
    else:
        loop = np.array([v for _, v in numeric])
    return Airfoil.from_loop(name, loop)


def read_dat(path: Path, name: str | None = None) -> Airfoil:
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_dat(text, name or path.stem.lower())
