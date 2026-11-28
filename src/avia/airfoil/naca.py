"""Генератор профілів NACA 4-digit (замкнута задня кромка)."""

from __future__ import annotations

import re

import numpy as np

from .geometry import Airfoil, cosine_stations

NACA4 = re.compile(r"^naca(\d)(\d)(\d{2})$")


def naca4(code: str, n: int = 201) -> Airfoil:
    """``code`` — чотири цифри, напр. "0009" або "2412"."""
    m = NACA4.match(f"naca{code}")
    if not m:
        raise ValueError(f"очікується 4 цифри NACA, отримано {code!r}")
    mc = int(m.group(1)) / 100
    p = int(m.group(2)) / 10
    t = int(m.group(3)) / 100

    x = cosine_stations(n)
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    if mc > 0 and p > 0:
        fwd = x < p
        yc = np.where(
            fwd, mc / p**2 * (2 * p * x - x**2), mc / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x**2)
        )
        dyc = np.where(fwd, 2 * mc / p**2 * (p - x), 2 * mc / (1 - p) ** 2 * (p - x))
    else:
        yc = np.zeros_like(x)
        dyc = np.zeros_like(x)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    loop = np.vstack([np.column_stack([xu[::-1], yu[::-1]]), np.column_stack([xl[1:], yl[1:]])])
    return Airfoil.from_loop(f"naca{code}", loop)
