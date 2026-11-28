from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.geometry import build_fuselage, build_tail, build_wing
from avia.mass import MassItem, Placement, balance, by_group, mass_items, total
from avia.mass.model import _sheet_mass, _strip_mass
from avia.parts2d import Part2D, build_fuselage_parts, build_rib_parts, build_tail_parts


def assemble(example_dir: Path, settings: str | None = None, incidence: float = 0.0):
    if settings:
        (example_dir / "settings.yaml").write_text(settings, encoding="utf-8")
    p = load_project(example_dir / "project.yaml")
    lib = AirfoilLibrary.for_project(p)
    w = build_wing(p, lib)
    ribs = build_rib_parts(p, w)
    fg = build_fuselage(p, lib.get(p.spec.wing.root_airfoil), incidence, 0.0)
    fp = build_fuselage_parts(p, fg)
    tg = build_tail(p, fg)
    tp = build_tail_parts(p, tg)
    items = mass_items(p, w, ribs, fg, fp, tg, tp, Placement(incidence, float(fg.top(0.0))))
    return p, w, fg, items


@pytest.fixture
def asm(example_dir):
    return assemble(example_dir)


def test_sheet_part_mass(asm):
    p = asm[0]
    part = Part2D("X", "balsa-2", box(0, 0, 100, 50), quantity=3)
    m = p.materials["balsa-2"]
    expected = 100 * 50 * m.thickness.measured * m.density * 1e-6 * 3
    assert _sheet_mass(p, part) == pytest.approx(expected)


def test_strip_mass(asm):
    p, w, _, _ = asm
    member = w.members[0]
    cap = p.materials[member.material]
    expected = cap.section.width * cap.section.height * member.length * cap.density * 1e-6 * 2
    assert _strip_mass(p, member) == pytest.approx(expected)


def test_total_is_weighted_average():
    items = [MassItem("a", "g", 10, (0, 0, 0)), MassItem("b", "g", 30, (100, 0, 20))]
    m, cg = total(items)
    assert m == 40
    assert cg == pytest.approx([75, 0, 15])


def test_all_items_symmetric_and_positive(asm):
    _, _, _, items = asm
    assert all(i.mass > 0 for i in items)
    m, cg = total(items)
    assert cg[1] == pytest.approx(0.0, abs=1.0)  # кабанчики трохи зміщені від осі
    groups = by_group(items)
    assert set(groups) >= {"wing", "fuselage", "tail", "components", "covering", "glue"}


def test_components_use_catalog_masses(asm):
    p, _, _, items = asm
    comp = {i.id: i.mass for i in items if i.group == "components"}
    assert comp["C-BATTERY"] == p.components["nimh-4xaaa"].mass
    assert sum(comp.values()) == pytest.approx(2 * 9.0 + 5.0 + 48.0)


def test_glue_is_factor_of_wood(asm):
    p, _, _, items = asm
    wood = sum(i.mass for i in items if i.group in ("wing", "fuselage", "tail"))
    glue = next(i for i in items if i.id == "GLUE")
    assert glue.mass == pytest.approx(p.settings.build.glue_factor * wood)


def test_covering_scales_with_setting(example_dir):
    base = by_group(assemble(example_dir)[3])["covering"]
    double = by_group(assemble(example_dir, "build:\n  covering_g_per_dm2: 0.70\n")[3])["covering"]
    assert double == pytest.approx(2 * base, rel=1e-6)


def test_wing_incidence_moves_wing_cg(example_dir):
    flat = [i for i in assemble(example_dir, incidence=0.0)[3] if i.group == "wing"]
    tilted = [i for i in assemble(example_dir, incidence=4.0)[3] if i.group == "wing"]
    _, c0 = total(flat)
    _, c1 = total(tilted)
    # ніс угору навколо ПК кореня: точки позаду ПК опускаються
    assert c1[2] < c0[2]


def test_balance_moves_battery_without_ballast(asm):
    _, _, fg, items = asm
    m, cg = total(items)
    target = cg[0] - 3  # трохи вперед — досить посунути акумулятор (≈24 мм)
    r = balance(items, fg, target)
    assert r.ballast == 0
    assert r.cg[0] == pytest.approx(target, abs=0.5)
    zone = next(z for z in fg.zones if z.kind == "battery")
    assert zone.x0 <= r.positions["C-BATTERY"] <= zone.x1


def test_balance_adds_ballast_when_needed(asm):
    _, _, fg, items = asm
    r = balance(items, fg, 40.0)
    assert r.ballast > 0
    assert r.cg[0] == pytest.approx(40.0, abs=1e-6)
    zb = next(z for z in fg.zones if z.kind == "ballast")
    ballast = next(i for i in r.items if i.id == "BALLAST")
    assert zb.x0 <= ballast.cg[0] <= zb.x1
    # акумулятор у крайньому передньому положенні
    zone = next(z for z in fg.zones if z.kind == "battery")
    battery = next(i for i in r.items if i.id == "C-BATTERY")
    assert r.positions["C-BATTERY"] == pytest.approx(zone.x0 + battery.length / 2)


def test_balance_warns_when_nose_heavy(asm):
    _, _, fg, items = asm
    r = balance(items, fg, 400.0)
    assert r.ballast == 0
    assert any("перевантажена на ніс" in w for w in r.warnings)


def test_design_prints_mass(example_dir, capsys):
    assert main(["design", str(example_dir / "project.yaml"), "--cg", "60"]) == 0
    out = capsys.readouterr().out
    assert "маса без баласту" in out and "баласт" in out
    m = float(out.split("маса без баласту: ")[1].split(" г")[0])
    assert 250 < m < 600  # планер 1.5 м
    assert np.isfinite(m)
