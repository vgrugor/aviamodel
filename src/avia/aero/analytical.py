"""Аналітична реалізація ``AeroModel`` (MVP, ADR-0003).

- крило й стабілізатор: несуча лінія Прандтля (Глауерт);
- скіс потоку на оперенні: Біо–Савар від вихрової системи крила з розподілом
  циркуляції несучої лінії, усереднений по лінії 1/4 хорд стабілізатора з вагою c·a₀
  (плоский слід, без згортання — як в AVL);
- нейтральна точка: зважування фокусів крила й оперення їхніми dCL/dα
  (з урахуванням η і скосу); фюзеляж не враховано (буде в задачі 09);
- балансування: на заданому CL моменти відносно ЦТ дорівнюють нулю; фюзеляж
  орієнтовано по потоку на розрахунковому режимі (кут установки крила = α крила);
- розрахунковий режим: мінімум швидкості зниження CD/CL^1.5 при CL ≤ cl_margin·CLmax
  (уточнений між вузлами сітки CL параболою);
- спіральна стійкість (Drela): B = (l_v / b)·(Γ / CL), Γ у градусах.
"""

from __future__ import annotations

import numpy as np

from .lifting_line import LiftingLine, downwash_per_alpha, sections
from .model import AeroResult, AircraftAero, Conditions, LiftingSurface
from .planform import at, planform

G = 9.80665
MU_AIR = 1.81e-5
"""Динамічна в'язкість повітря при 15 °C, Па·с."""


def _refine_min(x: np.ndarray, y: np.ndarray) -> float:
    """Мінімум y(x) між вузлами рівномірної сітки: вершина параболи через найменший вузол і
    двох сусідів. Біля пологого мінімуму сусідні вузли майже рівні, і вибір самого вузла
    перемикався від дрібних змін маси — ітерації ходили по колу між двома режимами."""
    i = int(np.argmin(y))
    if i == 0 or i == len(x) - 1:
        return float(x[i])
    h = float(x[1] - x[0])
    a, b, c = float(y[i - 1]), float(y[i]), float(y[i + 1])
    curv = a - 2 * b + c
    if curv <= 0:
        return float(x[i])
    return float(x[i] + np.clip(0.5 * h * (a - c) / curv, -h, h))


def tail_downwash_gradient(ll_wing: LiftingLine, tail: LiftingSurface, n: int = 40) -> float:
    """dε/dα, усереднений по розмаху стабілізатора з вагою c·a₀ (внесок у його підйомну силу)."""
    half = tail.stations[-1].y
    y = half * (np.arange(n) + 0.5) / n
    sec = sections(tail, y)
    x_qc = sec.x_le + 0.25 * sec.chord
    z = at(tail, y)["z"]
    pts = np.column_stack([x_qc, y, z])
    w = downwash_per_alpha(ll_wing, pts)
    weight = sec.chord * sec.a0
    return float(np.sum(w * weight) / np.sum(weight))


class AnalyticalAero:
    def __init__(self, n_terms: int = 40):
        self.n_terms = n_terms

    def analyze(self, aircraft: AircraftAero, conditions: Conditions) -> AeroResult:
        wing, tail = aircraft.wing, aircraft.htail
        pw, pt = planform(wing), planform(tail)
        ll_w = LiftingLine(wing, self.n_terms)
        ll_t = LiftingLine(tail, self.n_terms)

        x_ac_w = ll_w.x_ac()
        x_ac_t = ll_t.x_ac()
        l_h = x_ac_t - x_ac_w
        if l_h <= 0:
            raise ValueError("фокус оперення має бути позаду фокуса крила")
        deda = tail_downwash_gradient(ll_w, tail)

        eta = conditions.eta_h
        st_s = pt.area / pw.area
        a_w, a_t = ll_w.cl_alpha, ll_t.cl_alpha
        k_t = eta * st_s * a_t * (1.0 - deda)
        x_np = (a_w * x_ac_w + k_t * x_ac_t) / (a_w + k_t)
        mac = pw.mac
        x_cg = aircraft.x_cg

        alpha0_w = ll_w.alpha0
        alpha_stall, y_stall = ll_w.stall()
        cl_max_w = ll_w.cl(alpha_stall)

        def trim(cl_total: float) -> tuple[float, float]:
            """(α крила, CL оперення на його площі) для рівноваги на cl_total."""
            alpha = ll_w.alpha_for_cl(cl_total)
            cl_t = 0.0
            for _ in range(4):
                cm_ac = ll_w.cm_about(alpha, x_ac_w, mac)
                d_w = (x_cg - x_ac_w) / mac
                d_t = (x_ac_t - x_cg) / mac
                lift_t = (cm_ac + cl_total * d_w) / (d_w + d_t)  # на площі крила
                cl_t = lift_t / (eta * st_s)
                alpha = ll_w.alpha_for_cl(cl_total - lift_t)
            return alpha, cl_t

        def cd_total(cl_total: float) -> tuple[float, float, float]:
            alpha, cl_t = trim(cl_total)
            cd_w = ll_w.cd_profile(alpha) + ll_w.cdi(alpha)
            alpha_t_root = ll_t.alpha_for_cl(cl_t)
            cd_t = ll_t.cd_profile(alpha_t_root) + ll_t.cdi(alpha_t_root)
            return cd_w + eta * st_s * cd_t + conditions.cd0_extra, alpha, cl_t

        cls = np.arange(0.1, conditions.cl_margin * cl_max_w, 0.01)
        if len(cls) == 0:
            raise ValueError("CLmax крила замалий для пошуку розрахункового режиму")
        sink_index = np.array([cd_total(c)[0] / c**1.5 for c in cls])
        cl_d = _refine_min(cls, sink_index)
        cd_d, alpha_d, cl_t_d = cd_total(cl_d)

        # кути установки: фюзеляж по потоку на розрахунковому режимі
        eps = deda * (alpha_d - alpha0_w)
        alpha_t_root = ll_t.alpha_for_cl(cl_t_d)
        i_w = np.degrees(alpha_d)
        i_t = np.degrees(alpha_t_root + eps)  # α_t = α_тіла - ε + i_t, α_тіла = 0

        s_m2 = pw.area * 1e-6
        weight = aircraft.mass_g * 1e-3 * G
        rho = conditions.air_density
        v_d = float(np.sqrt(2 * weight / (rho * s_m2 * cl_d)))
        v_s = float(np.sqrt(2 * weight / (rho * s_m2 * cl_max_w)))

        gamma = ll_w.effective_dihedral_deg()
        l_v = aircraft.fin.x_ac - x_cg
        return AeroResult(
            wing=pw,
            htail=pt,
            cl_alpha_wing=a_w,
            alpha0_wing_deg=float(np.degrees(alpha0_w)),
            span_efficiency=ll_w.span_efficiency(alpha_d),
            cl_max_wing=cl_max_w,
            alpha_stall_deg=float(np.degrees(alpha_stall)),
            stall_station_y=y_stall,
            x_ac_wing=x_ac_w,
            cl_alpha_htail=a_t,
            downwash_gradient=deda,
            x_np=float(x_np),
            static_margin=float((x_np - x_cg) / mac),
            vh=pt.area * l_h / (pw.area * mac),
            vv=aircraft.fin.area * (aircraft.fin.x_ac - x_ac_w) / (pw.area * pw.span),
            dihedral_effective_deg=gamma,
            spiral_b=float(l_v / pw.span * gamma / cl_d),
            spiral_b_per_deg=float(l_v / pw.span / cl_d),
            cl_design=cl_d,
            alpha_design_deg=float(i_w),
            htail_incidence_deg=float(i_t),
            decalage_deg=float(i_w - i_t),
            v_design=v_d,
            sink_design=float(v_d * cd_d / cl_d),
            l_over_d=float(cl_d / cd_d),
            v_stall=v_s,
            wing_loading=aircraft.mass_g / (pw.area * 1e-4),
            re_root_design=float(rho * v_d * wing.stations[0].chord * 1e-3 / MU_AIR),
        )
