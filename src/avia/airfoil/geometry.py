"""Профіль (Airfoil): нормалізований, перерозбитий на спільні станції по хорді.

Після нормалізації передня кромка в (0, 0), середина задньої кромки в (1, 0).
Верхня й нижня поверхні задані на одних і тих самих станціях ``x`` (косинусне
розбиття), тому інтерполяція між профілями — це просто зважена сума ординат.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

STATIONS = 121
"""Кількість станцій по хорді на кожній поверхні (включно з кромками)."""

_DENSE = 4000

Array = NDArray[np.float64]


class AirfoilError(ValueError):
    """Координати профілю непридатні (замало точок, неправильний порядок тощо)."""


def cosine_stations(n: int = STATIONS) -> Array:
    beta = np.linspace(0.0, np.pi, n)
    return 0.5 * (1.0 - np.cos(beta))


@dataclass(frozen=True, eq=False)
class Airfoil:
    name: str
    x: Array
    """Станції по хорді, 0 → 1, косинусне розбиття."""
    upper: Array
    lower: Array

    # ---------------------------------------------------------------- побудова

    @classmethod
    def from_loop(cls, name: str, points: Array, n: int = STATIONS) -> Airfoil:
        """Зі замкнутого контуру в порядку Selig: ЗК → верх → ПК → низ → ЗК.

        Довільні масштаб, зсув і поворот хорди прибираються нормалізацією.
        """
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise AirfoilError(f"{name}: очікуються пари координат x y")
        pts = _drop_duplicates(pts)
        if len(pts) < 10:
            raise AirfoilError(f"{name}: замало точок ({len(pts)}), потрібно щонайменше 10")

        # Параметризація за довжиною дуги й сплайн через увесь контур.
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        spline = CubicSpline(s, pts, axis=0)

        te = 0.5 * (pts[0] + pts[-1])
        ss = np.linspace(0.0, s[-1], _DENSE)
        dense = spline(ss)
        i_le = int(np.argmax(np.linalg.norm(dense - te, axis=1)))
        # уточнення ПК між сусідніми щільними точками
        lo, hi = ss[max(i_le - 1, 0)], ss[min(i_le + 1, _DENSE - 1)]
        fine = np.linspace(lo, hi, 200)
        s_le = fine[int(np.argmax(np.linalg.norm(spline(fine) - te, axis=1)))]
        le = spline(s_le)

        chord_vec = te - le
        chord = float(np.linalg.norm(chord_vec))
        if chord <= 0:
            raise AirfoilError(f"{name}: нульова хорда")
        c, sn = chord_vec / chord
        rot = np.array([[c, sn], [-sn, c]])  # повертає хорду на вісь +X

        def normalized(param: Array) -> Array:
            return (spline(param) - le) @ rot.T / chord

        first = normalized(np.linspace(0.0, s_le, _DENSE))[::-1]  # ПК → ЗК
        second = normalized(np.linspace(s_le, s[-1], _DENSE))  # ПК → ЗК
        if first[:, 1].mean() < second[:, 1].mean():
            first, second = second, first  # контур був у зворотному напрямку

        x = cosine_stations(n)
        upper = _y_at(first, x, name, "верхня")
        lower = _y_at(second, x, name, "нижня")
        if np.any(upper[1:-1] < lower[1:-1] - 1e-6):
            raise AirfoilError(f"{name}: верхня й нижня поверхні перетинаються")
        return cls(name, x, upper, lower)

    # ------------------------------------------------------------ властивості

    def thickness(self) -> Array:
        """Товщина по вертикалі на кожній станції (частка хорди)."""
        return self.upper - self.lower

    def camber(self) -> Array:
        return 0.5 * (self.upper + self.lower)

    def max_thickness(self) -> tuple[float, float]:
        """(t/c, x/c) максимальної товщини."""
        return _peak(self.x, self.thickness())

    def max_camber(self) -> tuple[float, float]:
        """(f/c, x/c) максимальної кривизни середньої лінії."""
        return _peak(self.x, self.camber())

    @property
    def te_thickness(self) -> float:
        return float(self.upper[-1] - self.lower[-1])

    def loop(self) -> Array:
        """Замкнутий контур у порядку Selig (N, 2), хорда 1."""
        up = np.column_stack([self.x[::-1], self.upper[::-1]])
        low = np.column_stack([self.x[1:], self.lower[1:]])
        return np.vstack([up, low])


def interpolate(a: Airfoil, b: Airfoil, t: float) -> Airfoil:
    """Профіль між ``a`` (t=0) і ``b`` (t=1) — лінійно за ординатами."""
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"t має бути в [0, 1], отримано {t}")
    if a.x.shape != b.x.shape or not np.allclose(a.x, b.x):
        raise AirfoilError(f"{a.name} і {b.name} мають різні станції")
    if t == 0.0:
        return a
    if t == 1.0:
        return b
    return Airfoil(
        f"{a.name}→{b.name}@{t:.3f}",
        a.x,
        (1 - t) * a.upper + t * b.upper,
        (1 - t) * a.lower + t * b.lower,
    )


# ------------------------------------------------------------------ helpers


def _drop_duplicates(pts: Array) -> Array:
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9])
    return pts[keep]


def _y_at(surface: Array, x: Array, name: str, which: str) -> Array:
    """Ординати поверхні на станціях ``x``; інтерполяція за √x (гладко біля ПК)."""
    sx = np.clip(surface[:, 0], 0.0, None)
    if np.any(np.diff(sx) < -1e-4):
        raise AirfoilError(f"{name}: {which} поверхня не монотонна по x (перевірте порядок точок)")
    sx = np.maximum.accumulate(sx)
    u = np.sqrt(sx)
    keep = np.concatenate([[True], np.diff(u) > 1e-12])
    return np.interp(np.sqrt(x), u[keep], surface[keep, 1])


def _peak(x: Array, y: Array) -> tuple[float, float]:
    """Максимум з параболічним уточненням між станціями."""
    i = int(np.argmax(y))
    if 0 < i < len(x) - 1:
        xs, ys = x[i - 1 : i + 2], y[i - 1 : i + 2]
        a, b, c = np.polyfit(xs, ys, 2)
        if a < 0:
            xm = -b / (2 * a)
            if xs[0] <= xm <= xs[2]:
                return float(np.polyval([a, b, c], xm)), float(xm)
    return float(y[i]), float(x[i])
