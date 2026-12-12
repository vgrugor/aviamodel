from pathlib import Path

import pytest
import yaml

from avia.airfoil import AirfoilLibrary
from avia.cli import main
from avia.config import load_project
from avia.sizing import run_sizing
from avia.sizing.assembly import fuselage_np_shift


def run(example_dir: Path, edit=None, settings: str | None = None):
    p = example_dir / "project.yaml"
    if edit:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        edit(data)
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    if settings:
        (example_dir / "settings.yaml").write_text(settings, encoding="utf-8")
    project = load_project(p)
    return project, run_sizing(project, AirfoilLibrary.for_project(project))


@pytest.fixture
def sized(example_dir):
    return run(example_dir)


def test_example_converges_and_passes(sized):
    project, r = sized
    assert r.state.converged
    assert r.ok, [c for c in r.criteria if not c.ok]
    per_round = {}
    for it in r.iterations:
        per_round[it.round] = per_round.get(it.round, 0) + 1
    assert max(per_round.values()) < 10  # без коливань між полярами


def test_cg_at_target_static_margin(sized):
    project, r = sized
    sm = project.settings.criteria.static_margin
    assert r.state.static_margin == pytest.approx(0.5 * (sm.min + sm.max), abs=0.005)
    mac = r.state.aero.wing.mac
    assert r.state.balance.cg[0] == pytest.approx(r.state.x_np - r.state.static_margin * mac)


def test_incidences_applied_to_final_geometry(sized):
    _, r = sized
    asm = r.state.assembly
    assert asm.wing_incidence_deg == pytest.approx(r.state.aero.alpha_design_deg, abs=0.06)
    assert asm.stab_incidence_deg == pytest.approx(r.state.aero.htail_incidence_deg, abs=0.06)
    assert asm.fuselage.wing_incidence_deg == asm.wing_incidence_deg


def test_oversized_stab_is_reduced_keeping_hinge(sized):
    project, r = sized
    (ch,) = [c for c in r.changes if "стабілізатора" in c.parameter]
    assert ch.before == 400 and ch.after < 400
    lo, hi = project.settings.sizing.stab_scale.min, project.settings.sizing.stab_scale.max
    assert lo * 400 <= ch.after <= hi * 400
    f = project.settings.tail.elevator_chord_fraction
    s0, s1 = project.spec.tail.stabilizer, r.project.spec.tail.stabilizer
    assert s1.x_le + (1 - f) * s1.root_chord == pytest.approx(s0.x_le + (1 - f) * s0.root_chord)
    assert r.project.spec.span == project.spec.span  # розмах не чіпається


def test_heavy_loading_grows_chord(example_dir):
    project, r = run(example_dir, settings="criteria:\n  wing_loading: {max: 14}\n")
    chord = [c for c in r.changes if "хорда" in c.parameter]
    assert chord and chord[0].after > chord[0].before
    wl = next(c for c in r.criteria if c.key == "wing_loading")
    assert wl.ok or any("межі" in s for s in r.suggestions)


def test_unfixable_spiral_stops_with_advice(example_dir):
    project, r = run(example_dir, settings="criteria:\n  spiral_b: {min: 50}\n")
    assert not r.ok
    assert any("поліедр" in s for s in r.suggestions)
    dihedrals = [p.dihedral_deg for p in r.project.spec.wing.panels]
    assert dihedrals == [p.dihedral_deg for p in project.spec.wing.panels]  # V не змінено


def test_fuselage_shifts_np_forward(sized):
    _, r = sized
    shift = fuselage_np_shift(r.state.assembly, r.state.aero.wing.area, r.state.aero.cl_alpha_wing)
    assert shift < 0


def test_design_exit_code_on_failed_criteria(example_dir, capsys):
    (example_dir / "settings.yaml").write_text(
        "criteria:\n  spiral_b: {min: 50}\n", encoding="utf-8"
    )
    assert main(["design", str(example_dir / "project.yaml")]) == 3
    captured = capsys.readouterr()
    assert "❌ Спіральна стійкість" in captured.out
    assert "порада:" in captured.out
    assert "не проходить усі критерії" in captured.err


def test_polars_change_smoothly_between_re_nodes(example_dir, monkeypatch):
    """Між вузлами сітки Re — суміш сусідніх поляр, без стрибка на півкроці (інакше на
    малих Re ітерації маси/швидкості ходили по колу між двома режимами)."""
    from avia.aero import SectionAero
    from avia.sizing.assembly import SectionCache

    project = load_project(example_dir / "project.yaml")
    step = project.settings.sizing.re_step
    cache = SectionCache(project)
    # якість помітно росте з Re: cd0 ∝ 1/Re
    monkeypatch.setattr(cache, "_node", lambda af, re: SectionAero.thin(6.0, 1.0, 0.04 * step / re))
    lo = 3 * step
    cds = [float(cache.get(None, lo + f * step).cd_at(0.3)) for f in (0.0, 0.49, 0.51, 1.0)]
    assert cds[0] == pytest.approx(0.04 / 3)
    assert cds[3] == pytest.approx(0.01)
    assert abs(cds[1] - cds[2]) < 0.01 * cds[0]  # на півкроці — без стрибка
