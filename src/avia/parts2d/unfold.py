"""Розгортка лінійчатої поверхні між двома кривими на площину.

Поверхня задана двома ламаними однакової довжини ``a[i]`` і ``b[i]`` (3D); твірні
з'єднують ``a[i]`` з ``b[i]``. Кожен чотирикутник ділиться на два трикутники, які
розкладаються на площині зі збереженням довжин ребер — це точна розгортка для
поверхні одинарної кривизни (конус, циліндр). Якщо поверхня не розгортається
(закрутка, зміна профілю), відстані між протилежними кутами чотирикутників після
розгортки відрізняються від 3D — це міра похибки ``max_error``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Unfolded:
    a: Array
    """2D-точки першої кривої."""
    b: Array
    max_error: float
    """Найбільша розбіжність діагоналей чотирикутників, мм."""


def _cross(o: Array, a: Array, b: Array) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _place(p: Array, q: Array, d_p: float, d_q: float, away_from: Array | None) -> Array:
    """Точка на відстані d_p від p і d_q від q — по інший бік прямої pq, ніж ``away_from``
    (щоб трикутники смуги не накладалися)."""
    base = q - p
    L = float(np.linalg.norm(base))
    x = (d_p**2 - d_q**2 + L**2) / (2 * L)
    h = np.sqrt(max(d_p**2 - x**2, 0.0))
    ex = base / L
    ey = np.array([-ex[1], ex[0]])
    c1, c2 = p + x * ex + h * ey, p + x * ex - h * ey
    if away_from is None:
        return c2
    ref = _cross(p, q, away_from)
    return c1 if _cross(p, q, c1) * ref < 0 else c2


def _develop(a3: Array, b3: Array, diagonal_ab: bool) -> tuple[Array, Array]:
    """Розкладка смуги трикутниками; ``diagonal_ab`` — чотирикутник ділиться діагоналлю
    b_i–a_{i+1}, інакше a_i–b_{i+1}."""
    d = np.linalg.norm
    n = len(a3)
    a2 = np.zeros((n, 2))
    b2 = np.zeros((n, 2))
    b2[0] = [float(d(b3[0] - a3[0])), 0.0]
    prev: Array | None = None
    for i in range(n - 1):
        if diagonal_ab:
            a2[i + 1] = _place(
                a2[i], b2[i], float(d(a3[i + 1] - a3[i])), float(d(a3[i + 1] - b3[i])), prev
            )
            b2[i + 1] = _place(
                a2[i + 1],
                b2[i],
                float(d(b3[i + 1] - a3[i + 1])),
                float(d(b3[i + 1] - b3[i])),
                a2[i],
            )
            prev = a2[i]
        else:
            b2[i + 1] = _place(
                a2[i], b2[i], float(d(b3[i + 1] - a3[i])), float(d(b3[i + 1] - b3[i])), prev
            )
            a2[i + 1] = _place(
                a2[i],
                b2[i + 1],
                float(d(a3[i + 1] - a3[i])),
                float(d(a3[i + 1] - b3[i + 1])),
                b2[i],
            )
            prev = b2[i]
    return a2, b2


def _length(pts: Array) -> float:
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def unfold_ruled(a3: Array, b3: Array) -> Unfolded:
    """Розгортка; ``max_error`` — розтяг проміжних кривих поверхні.

    Будь-яку лінійчату поверхню можна «розкласти» трикутниками, але для
    нерозгортної (закрутка, зміна профілю) внутрішні лінії при цьому розтягуються:
    крива, що йде вздовж поверхні на частці t між краями, має в 3D іншу довжину, ніж
    у розгортці. Розгортна поверхня (конус, циліндр) дає нуль.
    """
    if a3.shape != b3.shape or len(a3) < 2:
        raise ValueError("криві мають бути однакової довжини (≥ 2 точки)")
    a2, b2 = _develop(a3, b3, True)
    err = 0.0
    for t in (0.25, 0.5, 0.75):
        c3 = (1 - t) * a3 + t * b3
        c2 = (1 - t) * a2 + t * b2
        err = max(err, abs(_length(c3) - _length(c2)))
    return Unfolded(a2, b2, err)
