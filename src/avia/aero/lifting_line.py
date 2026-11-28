"""Несуча лінія Прандтля, метод Глауерта (симетричне навантаження, непарні гармоніки).

Розв'язок лінійний за кутом атаки кореневої хорди α (рад): A(α) = α·Aᵤ + A₀,
тому один розклад матриці дає CL(α), розподіл cl(y), індуктивний опір і точку зриву
для будь-якого α. Стрілоподібність не моделюється (для малих кутів це прийнятно),
V/поліедр — через проєкцію на площину XY (розмах — проєкція).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Array, LiftingSurface
from .planform import at

N_TERMS = 40
_QUAD = 600


@dataclass(frozen=True)
class SpanSections:
    """Інтерпольовані по розмаху геометрія і 2D-характеристики в точках y."""

    y: Array
    chord: Array
    x_le: Array
    twist: Array
    """рад."""
    alpha0: Array
    """рад."""
    a0: Array
    cl_max: Array
    panel: Array
    t: Array


def sections(surface: LiftingSurface, y: Array) -> SpanSections:
    g = at(surface, y)
    st = surface.stations
    alpha0 = np.empty_like(y)
    a0 = np.empty_like(y)
    clmax = np.empty_like(y)
    for i in range(len(st) - 1):
        m = g["panel"] == i
        t = g["t"][m]
        sa, sb = st[i].section, st[i + 1].section
        alpha0[m] = (1 - t) * sa.alpha0_deg + t * sb.alpha0_deg
        a0[m] = (1 - t) * sa.cl_alpha + t * sb.cl_alpha
        clmax[m] = (1 - t) * sa.cl_max + t * sb.cl_max
    return SpanSections(
        y,
        g["chord"],
        g["x_le"],
        np.radians(g["twist_deg"]),
        np.radians(alpha0),
        a0,
        clmax,
        g["panel"].astype(int),
        g["t"],
    )


class LiftingLine:
    def __init__(self, surface: LiftingSurface, n: int = N_TERMS):
        self.surface = surface
        self.b = 2.0 * surface.stations[-1].y
        self.area = 2.0 * _half_area(surface)
        self.ar = self.b**2 / self.area
        self.n = np.arange(1, 2 * n, 2)  # 1, 3, 5, ...
        theta = np.arange(1, n + 1) * np.pi / (2 * n)  # (0, π/2], корінь при π/2
        self.theta = theta
        self.sec = sections(surface, 0.5 * self.b * np.cos(theta))
        mu = self.sec.chord * self.sec.a0 / (4 * self.b)
        sin_nt = np.sin(np.outer(theta, self.n))
        m = sin_nt * (self.n[None, :] * mu[:, None] + np.sin(theta)[:, None])
        rhs_u = mu * np.sin(theta)
        rhs_0 = mu * (self.sec.twist - self.sec.alpha0) * np.sin(theta)
        sol = np.linalg.solve(m, np.column_stack([rhs_u, rhs_0]))
        self.a_u, self.a_0 = sol[:, 0], sol[:, 1]

        # квадратура по θ для інтегралів уздовж розмаху
        tq = (np.arange(_QUAD) + 0.5) * (np.pi / 2) / _QUAD
        self._tq = tq
        self._wq = (np.pi / 2) / _QUAD * 0.5 * self.b * np.sin(tq)  # dy = (b/2) sinθ dθ
        self._secq = sections(surface, 0.5 * self.b * np.cos(tq))
        self._sin_q = np.sin(np.outer(tq, self.n))

    # ---------------------------------------------------------------- основне

    def coeffs(self, alpha: float) -> Array:
        return alpha * self.a_u + self.a_0

    @property
    def cl_alpha(self) -> float:
        return float(np.pi * self.ar * self.a_u[0])

    @property
    def alpha0(self) -> float:
        """Кут нульової підйомної сили (рад, за кореневою хордою)."""
        return float(-self.a_0[0] / self.a_u[0])

    def cl(self, alpha: float) -> float:
        return float(np.pi * self.ar * self.coeffs(alpha)[0])

    def alpha_for_cl(self, cl: float) -> float:
        return cl / self.cl_alpha + self.alpha0

    def cdi(self, alpha: float) -> float:
        a = self.coeffs(alpha)
        return float(np.pi * self.ar * np.sum(self.n * a**2))

    def span_efficiency(self, alpha: float) -> float:
        a = self.coeffs(alpha)
        delta = np.sum(self.n[1:] * (a[1:] / a[0]) ** 2)
        return float(1.0 / (1.0 + delta))

    def local_cl(self, alpha: float, quad: bool = False) -> Array:
        sec, s = (
            (self._secq, self._sin_q) if quad else (self.sec, np.sin(np.outer(self.theta, self.n)))
        )
        return 4 * self.b / sec.chord * (s @ self.coeffs(alpha))

    def stall(self) -> tuple[float, float]:
        """(α зриву, y станції, де local cl першим досягає cl_max)."""
        s = np.sin(np.outer(self.theta, self.n))
        k = 4 * self.b / self.sec.chord
        u, v = k * (s @ self.a_u), k * (s @ self.a_0)
        ok = u > 0
        alphas = np.where(ok, (self.sec.cl_max - v) / np.where(ok, u, 1), np.inf)
        i = int(np.argmin(alphas))
        return float(alphas[i]), float(self.sec.y[i])

    # ------------------------------------------------------- інтеграли (мм)

    def _x_qc(self) -> Array:
        return self._secq.x_le + 0.25 * self._secq.chord

    def x_ac(self) -> float:
        """Фокус: X, зважений приростом навантаження dΓ/dα."""
        g = self._sin_q @ self.a_u
        return float(np.sum(g * self._x_qc() * self._wq) / np.sum(g * self._wq))

    def cm_about(self, alpha: float, x_ref: float, mac: float) -> float:
        """CM відносно x_ref (на S·c̄ цієї поверхні): перерізні cm + плече підйомної сили."""
        sec = self._secq
        cl = self.local_cl(alpha, quad=True)
        cm_sec = self._section_values(cl, "cm_at")
        integrand = cm_sec * sec.chord**2 - cl * sec.chord * (self._x_qc() - x_ref)
        return float(2 * np.sum(integrand * self._wq) / (self.area * mac))

    def cd_profile(self, alpha: float) -> float:
        sec = self._secq
        cd = self._section_values(self.local_cl(alpha, quad=True), "cd_at")
        return float(2 * np.sum(cd * sec.chord * self._wq) / self.area)

    def effective_dihedral_deg(self) -> float:
        """Γ, зважений внеском у момент крену від ковзання: ∫ Γ(y) c a₀ y dy / ∫ c a₀ y dy."""
        st = self.surface.stations
        gam = np.array(
            [np.degrees(np.arctan2(b.z - a.z, b.y - a.y)) for a, b in zip(st, st[1:], strict=False)]
        )
        sec = self._secq
        w = sec.chord * sec.a0 * sec.y * self._wq
        return float(np.sum(gam[sec.panel] * w) / np.sum(w))

    def _section_values(self, cl: Array, method: str) -> Array:
        st = self.surface.stations
        sec = self._secq
        out = np.empty_like(cl)
        for i in range(len(st) - 1):
            m = sec.panel == i
            fa = getattr(st[i].section, method)(cl[m])
            fb = getattr(st[i + 1].section, method)(cl[m])
            out[m] = (1 - sec.t[m]) * fa + sec.t[m] * fb
        return out


def _half_area(surface: LiftingSurface) -> float:
    st = surface.stations
    return sum(0.5 * (a.chord + b.chord) * (b.y - a.y) for a, b in zip(st, st[1:], strict=False))


# ------------------------------------------------------------- скіс потоку


def _segment_velocity(p: Array, a: Array, b: Array, core: Array) -> Array:
    """Швидкість від прямолінійного вихрового відрізка a→b одиничної циркуляції (Біо–Савар).

    p: (N, 3), a, b: (M, 3), core: (M,) радіус ядра → (N, M, 3). Ядро (згладжування
    1/r² → 1/(r² + r_c²)) прибирає сингулярність, коли точка лежить у площині сліду
    між дискретними вихорами: дискретні вихори поводяться як розмазаний шар.
    """
    r1 = p[:, None, :] - a[None, :, :]
    r2 = p[:, None, :] - b[None, :, :]
    r0 = b - a
    cross = np.cross(r1, r2)
    c2 = np.sum(cross**2, axis=-1)
    n1 = np.linalg.norm(r1, axis=-1)
    n2 = np.linalg.norm(r2, axis=-1)
    dot = np.sum(r0[None] * (r1 / n1[..., None] - r2 / n2[..., None]), axis=-1)
    l2 = np.sum(r0**2, axis=-1)
    k = dot / (4 * np.pi * (c2 + (core**2 * l2)[None, :]))
    return cross * k[..., None]


def downwash_per_alpha(ll: LiftingLine, points: Array, n_horseshoes: int = 400) -> Array:
    """dε/dα у точках (мм): вихрова система крила з розподілом циркуляції несучої лінії
    (на одиницю α), плоский слід уздовж +X на висоті крила (як в AVL), без згортання."""
    b = ll.b
    s = 0.5 * b
    eta = -np.cos(np.linspace(0, np.pi, n_horseshoes + 1))  # вузли по всьому розмаху, -1..1
    y_nodes = s * eta
    y_mid = 0.5 * (y_nodes[1:] + y_nodes[:-1])
    theta_mid = np.arccos(np.abs(y_mid) / s)
    gamma = 2 * b * (np.sin(np.outer(theta_mid, ll.n)) @ ll.a_u)  # Γ/V на 1 рад α, мм

    g = at(ll.surface, np.abs(y_nodes))
    x_qc = g["x_le"] + 0.25 * g["chord"]
    nodes = np.column_stack([x_qc, y_nodes, g["z"]])
    far = 1e3 * b
    left, right = nodes[:-1], nodes[1:]
    left_far = left + [far, 0, 0]
    right_far = right + [far, 0, 0]
    # ядро вільних вихорів ≈ відстань між сусідніми вузлами
    dy = np.diff(y_nodes)
    spacing = np.concatenate([[dy[0]], 0.5 * (dy[1:] + dy[:-1]), [dy[-1]]])
    rc_left, rc_right = spacing[:-1], spacing[1:]
    rc_bound = 1e-6 * np.ones_like(dy)
    v = (
        _segment_velocity(points, left_far, left, rc_left)
        + _segment_velocity(points, left, right, rc_bound)
        + _segment_velocity(points, right, right_far, rc_right)
    )
    w = -(v[..., 2] @ gamma)  # униз — додатний скіс
    return w
