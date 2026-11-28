"""Фюзеляж вільнолітаючої моделі й підбір довжини носа (задача free-flight 03)."""

from pathlib import Path

import pytest
from test_foam_schema import edit
from test_free_flight_schema import strip_controls

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.geometry import build_fuselage
from avia.geometry.fuselage import FormerKind
from avia.mass.balance import LEAD_G_PER_MM3, balance, bay_volume
from avia.mass.model import MassItem
from avia.sizing import run_sizing
from avia.sizing.nose import fit_nose, nose_length, with_nose


@pytest.fixture
def free_project(example_dir: Path):
    return load_project(edit(example_dir, strip_controls))


def fuselage(project):
    af = AirfoilLibrary.for_project(project).get(project.spec.wing.root_airfoil)
    return build_fuselage(project, af, 3.0, 1.0)


def test_free_fuselage_has_only_ballast_bay(free_project):
    fg = fuselage(free_project)
    assert [z.kind for z in fg.zones] == ["ballast"]
    assert not any(f.kind is FormerKind.servo for f in fg.formers)
    assert not any("серво" in w for w in fg.warnings)


def test_rc_fuselage_zones_unchanged(example_dir: Path):
    fg = fuselage(load_project(example_dir / "project.yaml"))
    assert [z.kind for z in fg.zones] == ["ballast", "battery", "servo", "receiver"]


def test_with_nose_scales_nose_nodes_only(free_project):
    spec = free_project.spec
    l0 = nose_length(spec)
    p = with_nose(free_project, 2 * l0)
    f0, f1 = spec.fuselage, p.spec.fuselage
    assert nose_length(p.spec) == pytest.approx(2 * l0)
    for a, b in zip(f0.side, f1.side, strict=True):
        assert b.x == pytest.approx(2 * a.x if a.x < 0 else a.x)
        assert (b.top, b.bottom) == (a.top, a.bottom)
    for a, b in zip(f0.plan, f1.plan, strict=True):
        assert b.x == pytest.approx(2 * a.x if a.x < 0 else a.x)
    assert p.spec.free_flight


def test_fit_nose_finds_trim_ballast(free_project):
    # баласт спадає з довжиною носа; шукаємо, де лишається запас trim_ballast (2 г)
    calls = []

    def ballast_at(p):
        length = nose_length(p.spec)
        calls.append(length)
        return max(0.0, 20.0 - 0.1 * length)  # 2 г при 180 мм

    p, fit = fit_nose(free_project, ballast_at)
    assert fit.length == pytest.approx(180, abs=2.5)
    assert nose_length(p.spec) == pytest.approx(fit.length)
    assert fit.ballast >= 2.0 and not fit.note
    assert len(calls) < 12


def test_fit_nose_reports_limits(free_project):
    _, fit = fit_nose(free_project, lambda p: 50.0)
    x_stab = free_project.spec.tail.stabilizer.x_le
    assert fit.length == pytest.approx(0.75 * x_stab) and "nose_length.max" in fit.note
    _, fit = fit_nose(free_project, lambda p: 0.0)
    assert fit.length == 60 and "nose_length.min" in fit.note


def test_ballast_that_does_not_fit_bay_warns(free_project):
    fg = fuselage(free_project)
    cap = bay_volume(fg) * LEAD_G_PER_MM3
    assert cap > 0
    # хвіст настільки важкий, що баласту треба більше, ніж свинцю влізе у відсік
    heavy_tail = [MassItem("TAIL", "tail", 5 * cap, (400.0, 0.0, 0.0))]
    res = balance(heavy_tail, fg, target_x=40.0)
    assert res.ballast > cap
    assert any("не вміщується у відсік баласту" in w for w in res.warnings)


def test_free_flight_sizing_fits_nose(free_project):
    result = run_sizing(free_project, AirfoilLibrary.for_project(free_project))
    assert result.nose is not None
    st = result.state
    assert "components" not in {i.group for i in st.balance.items}
    # ніс підібрано: або баласт ≈ запас, або впираємося в межу з поясненням
    assert st.balance.ballast >= 1.5 or result.nose.note
    sm = {c.key: c for c in result.criteria}["static_margin"]
    assert sm.ok


def test_rc_sizing_has_no_nose_fit(example_dir: Path):
    project = load_project(example_dir / "project.yaml")
    assert run_sizing(project, AirfoilLibrary.for_project(project)).nose is None


def test_design_runs_for_free_flight(example_dir: Path, capsys):
    code = main(["design", str(edit(example_dir, strip_controls))])
    assert code in (0, 3)  # 3 — критерії; головне, що цикл проходить до кінця
    out = capsys.readouterr().out
    assert "ніс:" in out and "баласт" in out
    assert "кабанчик" not in out and "тяга P-" not in out
