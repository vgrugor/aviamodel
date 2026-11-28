"""Інтеграли по розмаху для поверхні з лінійними панелями."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .model import Array, LiftingSurface, Planform, Station

_GL_X, _GL_W = np.polynomial.legendre.leggauss(4)


def lerp(a: Station, b: Station, y: Array) -> dict[str, Array]:
    t = (y - a.y) / (b.y - a.y)
    return {
        k: (1 - t) * getattr(a, k) + t * getattr(b, k) for k in ("x_le", "z", "chord", "twist_deg")
    }


def at(surface: LiftingSurface, y: Array) -> dict[str, Array]:
    """Лінійна інтерполяція геометрії станцій у точках y (0 ≤ y ≤ y_tip)."""
    st = surface.stations
    ys = np.array([s.y for s in st])
    y = np.asarray(y, dtype=float)
    idx = np.clip(np.searchsorted(ys, y, side="right") - 1, 0, len(st) - 2)
    out = {k: np.empty_like(y) for k in ("x_le", "z", "chord", "twist_deg", "t", "panel")}
    for i in range(len(st) - 1):
        m = idx == i
        if not np.any(m):
            continue
        part = lerp(st[i], st[i + 1], y[m])
        for k, v in part.items():
            out[k][m] = v
        out["t"][m] = (y[m] - st[i].y) / (st[i + 1].y - st[i].y)
        out["panel"][m] = i
    return out


def integrate(surface: LiftingSurface, f: Callable[[Array], Array]) -> float:
    """∫ f(y) dy по правій половині, Гаусс-Лежандр по кожній панелі."""
    total = 0.0
    st = surface.stations
    for a, b in zip(st, st[1:], strict=False):
        y = 0.5 * (b.y - a.y) * _GL_X + 0.5 * (b.y + a.y)
        total += 0.5 * (b.y - a.y) * float(np.dot(_GL_W, f(y)))
    return total


def planform(surface: LiftingSurface) -> Planform:
    c = lambda y: at(surface, y)["chord"]  # noqa: E731
    half = integrate(surface, c)
    area = 2 * half
    span = 2 * surface.stations[-1].y
    mac = 2 * integrate(surface, lambda y: c(y) ** 2) / area
    x_le_mac = 2 * integrate(surface, lambda y: c(y) * at(surface, y)["x_le"]) / area
    y_mac = 2 * integrate(surface, lambda y: c(y) * y) / area
    taper = surface.stations[-1].chord / surface.stations[0].chord
    return Planform(area, span, span**2 / area, mac, x_le_mac, y_mac, taper)
