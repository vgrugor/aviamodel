"""Підбір профілю: перебір кандидатів (задача airfoil-search/02)."""

import json
import shutil
from pathlib import Path

import pytest

from avia.airfoil import AirfoilLibrary
from avia.airfoil.xfoil import XfoilError
from avia.cli import main
from avia.config import load_project
from avia.sizing import survey as sv

ROOT = Path(__file__).parent.parent


@pytest.fixture
def free(tmp_path):
    dst = tmp_path / "free800"
    shutil.copytree(ROOT / "examples/free800", dst, ignore=shutil.ignore_patterns("out"))
    return load_project(dst / "project.yaml")


def test_candidates_include_library_naca_and_current():
    lib = AirfoilLibrary()
    cands = sv.candidates(lib, "MyFoil")
    names = [n for n, _ in cands]
    assert names[0] == "myfoil"  # поточний — першим
    assert {"e214", "sd7062", "ag35"} <= set(names)
    assert "naca2412" in names and "naca6414" in names
    assert len(names) == len(set(names))


def test_with_airfoil_one_profile_for_whole_wing(free):
    p = sv.with_airfoil(free, "e214")
    assert p.spec.wing.root_airfoil == "e214"
    assert all(panel.tip_airfoil is None for panel in p.spec.wing.panels)
    assert free.spec.wing.root_airfoil == "naca2412"  # оригінал не змінено


def test_free_flight_nose_fitted_once(free):
    base = sv.prepare(free, AirfoilLibrary.for_project(free), timeout=15)
    assert base.settings.aero.xfoil_timeout == 15
    assert base.settings.free_flight.fit_nose is False
    assert -base.spec.fuselage.side[0].x > 110  # ніс уже підібраний і зафіксований


def test_survey_rows(free, monkeypatch):
    real = sv.run_sizing

    def fake_run(project, library):
        if project.spec.wing.root_airfoil == "naca2414":
            raise XfoilError("XFOIL не завершився за 30 с (naca2414)")
        return real(project, library)

    monkeypatch.setattr(sv, "run_sizing", fake_run)
    seen = []
    rows = sv.survey(
        free, names=["ag35", "naca4314", "naca2414"], progress=lambda i, n, a: seen.append(a)
    )
    by = {r.airfoil: r for r in rows}
    assert set(by) == {"naca2412", "ag35", "naca4314", "naca2414"} and len(seen) == 4
    assert by["naca2412"].current and not by["naca4314"].current
    assert by["ag35"].status == "unfit" and "затонкий" in by["ag35"].reason
    assert by["naca2414"].status == "xfoil" and "не зійшовся" in by["naca2414"].reason
    ok = [r for r in rows if r.status == "ok"]
    assert [r.airfoil for r in rows[: len(ok)]] == [r.airfoil for r in ok]  # спершу пораховані
    good = [r for r in ok if r.criteria_ok]
    assert ok[: len(good)] == good  # що проходять критерії — першими
    assert [r.sink for r in good] == sorted(r.sink for r in good)
    for r in ok:
        assert r.l_over_d > 0 and r.mass > 0 and r.bevel and r.thickness > 9


def test_cli_writes_json(free, capsys):
    out = free.base_dir / "out"
    assert main(["airfoils", str(free.base_dir / "project.yaml"), "--only", "e214"]) == 0
    text = capsys.readouterr().out
    assert "профіль 2/2: e214" in text and "XFOIL при Re < 50 000" in text
    data = json.loads((out / "airfoils.json").read_text(encoding="utf-8"))
    assert data["current"] == "naca2412"
    assert {r["airfoil"] for r in data["rows"]} == {"naca2412", "e214"}


@pytest.mark.parametrize(
    "airfoil,weak", [("naca2410", True), ("sd7037", True), ("naca2412", False), ("naca2414", False)]
)
def test_weak_rib_under_spar_slot_is_unfit(free, airfoil, weak):
    """Над прорізом під стінку лонжерона («у замок») має лишатися не менше мінімальної перемички."""
    lib = AirfoilLibrary.for_project(free)
    issue = sv.construction_issue(sv.with_airfoil(free, airfoil), lib)
    if weak:
        assert issue and "слабка над прорізом лонжерона" in issue
    else:
        assert issue is None
