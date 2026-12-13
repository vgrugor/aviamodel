from pathlib import Path

import numpy as np
import pytest
from support.avl import find_avl, run_avl

from avia.aero import (
    AircraftAero,
    AnalyticalAero,
    Conditions,
    Fin,
    LiftingLine,
    LiftingSurface,
    SectionAero,
    Station,
    conditions_from,
    downwash_per_alpha,
    planform,
)
from avia.airfoil import PolarRequest
from avia.airfoil.xfoil import parse_polar_file
from avia.config import load_settings

THIN = SectionAero.thin(2 * np.pi, 1.2, 0.012)
DATA = Path(__file__).parent / "data"


def rect(span_half=300.0, chord=100.0, section=THIN, name="w", x=0.0, z=0.0, twist=0.0, inc=0.0):
    return LiftingSurface(
        name,
        (Station(0, x, z, chord, 0, section), Station(span_half, x, z, chord, twist, section)),
        incidence_deg=inc,
    )


def glider(x_cg=60.0, tail_scale=1.0):
    w = LiftingSurface(
        "Wing",
        (
            Station(0, 0, 0, 180, 0, THIN),
            Station(450, 6, 15.7, 170, 0, THIN),
            Station(750, 25, 68.6, 110, -2, THIN),
        ),
    )
    t = LiftingSurface(
        "Stab",
        (
            Station(0, 700, 30, 110 * tail_scale, 0, THIN),
            Station(200 * tail_scale, 720, 30, 80 * tail_scale, 0, THIN),
        ),
    )
    return AircraftAero(w, t, Fin(12000, 780), x_cg=x_cg, mass_g=380)


# ------------------------------------------------------------------ planform


def test_planform_trapezoid():
    s = LiftingSurface("t", (Station(0, 0, 0, 200, 0, THIN), Station(500, 50, 0, 100, 0, THIN)))
    p = planform(s)
    lam = 0.5
    assert p.area == pytest.approx(2 * 500 * 150)
    assert p.span == 1000
    assert p.mac == pytest.approx(2 / 3 * 200 * (1 + lam + lam**2) / (1 + lam))
    assert p.y_mac == pytest.approx(500 / 3 * (1 + 2 * lam) / (1 + lam))
    assert p.x_le_mac == pytest.approx(50 * p.y_mac / 500)
    assert p.taper == lam


# --------------------------------------------------------------- lifting line


def test_elliptic_wing_matches_theory():
    ys = np.linspace(0, 500, 80)
    c = 100 * np.sqrt(np.clip(1 - (ys / 500) ** 2, 1e-6, None))
    c[-1] = 0.5
    ll = LiftingLine(
        LiftingSurface(
            "e", tuple(Station(y, -cc / 4, 0, cc, 0, THIN) for y, cc in zip(ys, c, strict=True))
        )
    )
    assert ll.span_efficiency(0.1) > 0.999
    assert ll.cl_alpha == pytest.approx(2 * np.pi / (1 + 2 / ll.ar), rel=1e-3)


def test_rectangular_ar6_glauert():
    # класичний результат Глауерта для λ=1, AR=6: δ ≈ 0.05, τ ≈ 0.17
    ll = LiftingLine(rect())
    assert ll.span_efficiency(0.1) == pytest.approx(0.953, abs=0.005)
    assert ll.cl_alpha == pytest.approx(2 * np.pi / (1 + 2 * np.pi * 1.17 / (np.pi * 6)), rel=0.01)


def test_induced_drag_consistent_with_e():
    ll = LiftingLine(rect())
    a = np.radians(4)
    cl = ll.cl(a)
    assert ll.cdi(a) == pytest.approx(cl**2 / (np.pi * ll.ar * ll.span_efficiency(a)), rel=1e-9)


def test_cambered_untwisted_wing_alpha0_equals_section():
    sec = SectionAero(
        -3.0, 2 * np.pi, 1.2, np.array([-1, 1.5]), np.array([0.01, 0.01]), np.zeros(2)
    )
    ll = LiftingLine(rect(section=sec))
    assert np.degrees(ll.alpha0) == pytest.approx(-3.0, abs=1e-6)


def test_washout_raises_zero_lift_angle_and_moves_stall_inboard():
    flat = LiftingLine(rect(twist=0.0))
    wash = LiftingLine(rect(twist=-3.0))
    assert np.degrees(wash.alpha0) > np.degrees(flat.alpha0)
    assert wash.stall()[1] < 0.3 * 300


def test_strong_taper_stalls_outboard():
    s = LiftingSurface("t", (Station(0, 0, 0, 200, 0, THIN), Station(600, 140, 0, 50, 0, THIN)))
    _, y = LiftingLine(s).stall()
    assert y > 0.5 * 600


def test_unswept_rect_ac_at_quarter_chord():
    assert LiftingLine(rect(x=10.0)).x_ac() == pytest.approx(10.0 + 25.0, abs=1e-6)


def test_section_moment_integrates_to_cm_ac():
    sec = SectionAero(
        -2.0, 2 * np.pi, 1.2, np.array([-1, 1.5]), np.array([0.01, 0.01]), np.full(2, -0.05)
    )
    ll = LiftingLine(rect(section=sec))
    for a in (0.0, 0.05, 0.1):
        assert ll.cm_about(a, ll.x_ac(), 100.0) == pytest.approx(-0.05, abs=1e-6)


def test_effective_dihedral_constant_v():
    z_tip = 300 * np.tan(np.radians(5))
    s = LiftingSurface("v", (Station(0, 0, 0, 100, 0, THIN), Station(300, 0, z_tip, 100, 0, THIN)))
    assert LiftingLine(s).effective_dihedral_deg() == pytest.approx(5.0)


def test_section_from_real_polar_shape():
    p = parse_polar_file((DATA / "xfoil_polar_sample.txt").read_text(), "x", PolarRequest(re=1e5))
    s = SectionAero.from_polar(p)
    assert s.alpha0_deg == pytest.approx(-3.0)
    assert s.cl_max == pytest.approx(1.2)
    assert float(s.cd_at(0.5)) == pytest.approx(0.010, abs=1e-4)


# ------------------------------------------------------------- whole aircraft


def test_downwash_far_field_limit():
    # далеко позаду еліптичного крила в його площині: ε = 2·CL/(π·AR) → dε/dα = 2·CLα/(π·AR)
    ys = np.linspace(0, 500, 80)
    c = 100 * np.sqrt(np.clip(1 - (ys / 500) ** 2, 1e-6, None))
    c[-1] = 0.5
    st = tuple(Station(y, -cc / 4, 0, cc, 0, THIN) for y, cc in zip(ys, c, strict=True))
    ll = LiftingLine(LiftingSurface("e", st))
    w = downwash_per_alpha(ll, np.array([[2e5, 0.0, 0.0], [2e5, 200.0, 0.0]]))
    assert w == pytest.approx(2 * ll.cl_alpha / (np.pi * ll.ar), rel=0.015)


def test_downwash_decreases_with_tail_height():
    ll = LiftingLine(rect(500, 150))
    w = downwash_per_alpha(ll, np.array([[650.0, 100.0, 0.0], [650.0, 100.0, 150.0]]))
    assert 0.2 < w[0] < 0.6 and w[1] < w[0]


def test_neutral_point_without_tail_is_wing_ac():
    ac = glider(tail_scale=1e-3)
    r = AnalyticalAero().analyze(ac, Conditions())
    assert r.x_np == pytest.approx(r.x_ac_wing, abs=0.5)


def test_static_margin_and_trim_trends():
    r_aft = AnalyticalAero().analyze(glider(x_cg=80), Conditions())
    r_fwd = AnalyticalAero().analyze(glider(x_cg=50), Conditions())
    assert r_fwd.static_margin > r_aft.static_margin > 0
    assert r_fwd.x_np == pytest.approx(r_aft.x_np)  # NP не залежить від ЦТ
    # передній ЦТ потребує більшого декаланжу
    assert r_fwd.decalage_deg > r_aft.decalage_deg > 0


def test_design_point_physics():
    r = AnalyticalAero().analyze(glider(), Conditions())
    assert 0.1 < r.cl_design <= 0.85 * r.cl_max_wing + 1e-9
    assert r.v_stall < r.v_design
    assert r.sink_design == pytest.approx(r.v_design / r.l_over_d)
    assert r.wing_loading == pytest.approx(380 / (r.wing.area * 1e-4))
    assert r.spiral_b > 0 and r.vh > 0 and r.vv > 0


def test_conditions_from_settings():
    c = conditions_from(load_settings(None))
    assert c.eta_h == 0.9 and c.air_density == 1.225


def glider_2000():
    w = LiftingSurface(
        "Wing",
        (
            Station(0, 0, 0, 200, 0, THIN),
            Station(500, 5, 26, 180, 0, THIN),
            Station(1000, 40, 113, 100, -3, THIN),
        ),
    )
    t = LiftingSurface(
        "Stab", (Station(0, 900, 40, 130, 0, THIN), Station(250, 930, 40, 90, 0, THIN))
    )
    return AircraftAero(w, t, Fin(15000, 1000), x_cg=70, mass_g=700)


def rect_low_ar():
    return AircraftAero(
        rect(500, 150, name="Wing"),
        rect(180, 90, name="Stab", x=650, z=20),
        Fin(10000, 700),
        x_cg=40,
        mass_g=400,
    )


@pytest.mark.avl
@pytest.mark.parametrize(
    ("make", "tol"),
    [
        # планери MVP (AR крила 9–11, AR стабілізатора ~4): похибка ≤ 2% САХ
        (glider, 0.02),
        (lambda: glider(tail_scale=0.8), 0.02),
        (glider_2000, 0.02),
        # низький AR (крило 6.7, оперення 4, коротке плече): несуча лінія завищує
        # нахил CLα оперення — допуск 3% САХ
        (rect_low_ar, 0.03),
    ],
    ids=["glider", "glider-small-tail", "glider-2000", "rect-low-ar"],
)
def test_neutral_point_matches_avl(make, tol, tmp_path: Path):
    if find_avl() is None:
        pytest.skip("AVL не встановлено")
    ac = make()
    # AVL не має η: для звірки беремо η = 1
    r = AnalyticalAero().analyze(ac, Conditions(eta_h=1.0))
    ref = run_avl(ac, tmp_path)
    assert abs(r.x_np - ref["Xnp"]) / r.wing.mac < tol


def test_section_blend_is_linear_between_two_polars():
    a = SectionAero.thin(2 * np.pi, 1.0, 0.02)
    b = SectionAero.thin(2 * np.pi, 1.2, 0.01)
    assert SectionAero.blend(a, b, 0.0) is a
    assert SectionAero.blend(a, b, 1.0) is b
    m = SectionAero.blend(a, b, 0.25)
    assert m.cl_max == pytest.approx(1.05)
    assert float(m.cd_at(0.5)) == pytest.approx(0.0175)
    assert m.cl[-1] == pytest.approx(1.05)


def test_design_cl_minimum_is_refined_between_grid_points():
    from avia.aero.analytical import _refine_min

    x = np.arange(0.1, 1.0, 0.01)
    assert _refine_min(x, (x - 0.613) ** 2) == pytest.approx(0.613, abs=1e-9)
    # пологий злам: обидва сусідні вузли майже рівні — вершина між ними, а не стрибок
    y = np.abs(x - 0.615)
    assert 0.61 <= _refine_min(x, y) <= 0.62
    assert _refine_min(x, x) == pytest.approx(0.1)  # мінімум на краю — сам вузол
