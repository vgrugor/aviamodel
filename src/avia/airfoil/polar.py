"""Поляра профілю (Polar): CL, CD, CM від кута атаки при заданих Re, M, Ncrit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Polar:
    airfoil: str
    re: float
    mach: float
    ncrit: float
    alpha: Array
    """Градуси, зростають."""
    cl: Array
    cd: Array
    cm: Array

    def __post_init__(self) -> None:
        n = len(self.alpha)
        if not (len(self.cl) == len(self.cd) == len(self.cm) == n):
            raise ValueError("масиви поляри різної довжини")

    def __len__(self) -> int:
        return len(self.alpha)

    # --------------------------------------------------------- характеристики

    def cl_max(self) -> tuple[float, float]:
        """(CLmax, α при CLmax)."""
        i = int(np.argmax(self.cl))
        return float(self.cl[i]), float(self.alpha[i])

    def cd_min(self) -> tuple[float, float]:
        """(CDmin, CL при CDmin)."""
        i = int(np.argmin(self.cd))
        return float(self.cd[i]), float(self.cl[i])

    def _attached(self) -> tuple[Array, Array, Array, Array]:
        """Гілка до зриву: від найменшого α до α при CLmax."""
        i = int(np.argmax(self.cl))
        return self.alpha[: i + 1], self.cl[: i + 1], self.cd[: i + 1], self.cm[: i + 1]

    def alpha_zero_lift(self) -> float:
        a, cl, _, _ = self._attached()
        if cl[0] > 0 or cl[-1] < 0:
            raise ValueError(f"{self.airfoil}: поляра не перетинає CL = 0")
        return float(np.interp(0.0, cl, a))

    def cl_alpha(self) -> float:
        """Нахил CL(α) на лінійній ділянці, 1/рад."""
        a, cl, _, _ = self._attached()
        clmax = cl[-1]
        mask = (cl > 0.1) & (cl < 0.7 * clmax)
        if mask.sum() < 3:
            mask = slice(None)
        slope = np.polyfit(a[mask], cl[mask], 1)[0]
        return float(slope * 180.0 / np.pi)

    def at_cl(self, cl: float) -> tuple[float, float, float]:
        """(α, CD, CM) при заданому CL на гілці до зриву (лінійна інтерполяція)."""
        a, c, d, m = self._attached()
        if not c[0] <= cl <= c[-1]:
            raise ValueError(f"{self.airfoil}: CL {cl} поза діапазоном [{c[0]:.3f}, {c[-1]:.3f}]")
        order = np.argsort(c)
        return (
            float(np.interp(cl, c[order], a[order])),
            float(np.interp(cl, c[order], d[order])),
            float(np.interp(cl, c[order], m[order])),
        )

    # ------------------------------------------------------------- серіалізація

    def to_dict(self) -> dict:
        return {
            "airfoil": self.airfoil,
            "re": self.re,
            "mach": self.mach,
            "ncrit": self.ncrit,
            "alpha": self.alpha.tolist(),
            "cl": self.cl.tolist(),
            "cd": self.cd.tolist(),
            "cm": self.cm.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Polar:
        return cls(
            d["airfoil"],
            d["re"],
            d["mach"],
            d["ncrit"],
            *(np.asarray(d[k], dtype=float) for k in ("alpha", "cl", "cd", "cm")),
        )
