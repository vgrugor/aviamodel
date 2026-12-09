"""Без верхніх виступів (foam.upper_tabs: false) і запас верху обшивки за ЗК
(foam.skin_te_allowance_upper)."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from foam_support import make_foam_project
from shapely.geometry import LineString, Polygon

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import build_wing
from avia.parts2d import build_sheeting_parts
from avia.parts2d.foam_ribs import build_foam_rib_parts
from avia.parts2d.spar_web import build_spar_web_parts

SRC = Path(__file__).parent.parent / "examples" / "glider"


def build(tmp_path: Path, name: str, **foam):
    d = tmp_path / name
    shutil.copytree(SRC, d, ignore=shutil.ignore_patterns("out"))
    p = make_foam_project(d)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["root_airfoil"] = "naca2412"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    foam = {"skin_neutral_depth": 0.0, **foam}
    with (d / "settings.yaml").open("a", encoding="utf-8") as f:
        f.write("foam:\n" + "".join(f"  {k}: {str(v).lower()}\n" for k, v in foam.items()))
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    return d, project, wing


def skins(project, wing):
    return {q.id: q for q in build_sheeting_parts(project, wing) if "-SKIN-" in q.id}


def fold_frame(q):
    """(початок лінії згину, нормаль до неї) — знак проєкції: бік від згину."""
    fold = LineString(q.engrave[0])
    f0, f1 = np.asarray(fold.coords[0]), np.asarray(fold.coords[-1])
    return f0, np.array([-(f1 - f0)[1], (f1 - f0)[0]]) / fold.length


def lower_sign(q):
    """Знак нижньої половини: вона коротша."""
    f0, n = fold_frame(q)
    ys = (np.asarray(q.outline.exterior.coords) - f0) @ n
    return -1.0 if abs(ys.min()) < abs(ys.max()) else 1.0


def side_of(q, geom):
    f0, n = fold_frame(q)
    return float(np.dot(np.asarray(geom.centroid.coords[0]) - f0, n)) * lower_sign(q)


def test_skin_without_upper_slots_and_notches(tmp_path):
    """Без верхніх виступів у розгортці немає верхніх пазів (нервюр і стінки) і відкритих
    вирізів під торцеві нервюри стику на верхній половині; нижні — ті самі."""
    _, p1, w1 = build(tmp_path, "with")
    _, p0, w0 = build(tmp_path, "without", upper_tabs=False)
    with_, without = skins(p1, w1), skins(p0, w0)
    assert with_.keys() == without.keys()
    for pid, q in without.items():
        holes = [Polygon(h) for h in q.outline.interiors]
        assert holes and all(side_of(q, h) > 0 for h in holes), pid  # лише низ
        n_with = len(with_[pid].outline.interiors)
        assert len(holes) * 2 == n_with, pid
        # що додалося — верхні пази й вирізи заповнені; нічого не зникло. Нижні вирізи біля
        # стику трохи мілкіші: торцева нервюра без верхніх виступів ближче до площини стику
        # (joint_setback)
        added = q.outline.difference(with_[pid].outline)
        big = [g for g in getattr(added, "geoms", [added]) if g.area > 10.0]
        assert big and all(side_of(q, g) < 0 for g in big), pid
        assert added.area - sum(g.area for g in big) < 12.0, pid
        assert with_[pid].outline.difference(q.outline).area < 0.05, pid


def test_ribs_and_web_without_upper_tabs(tmp_path):
    """Нервюри й стінка без верхніх виступів: нижні лишаються, верх — урівень з
    внутрішньою поверхнею обшивки (тіло нижче на товщину обшивки)."""
    _, p1, w1 = build(tmp_path, "with")
    _, p0, w0 = build(tmp_path, "without", upper_tabs=False)
    skin_t = p1.materials["xps-3"].thickness.measured
    fs = p1.settings.foam
    r1 = {r.id: r for r in build_foam_rib_parts(p1, w1)}
    r0 = {r.id: r for r in build_foam_rib_parts(p0, w0)}
    tabbed = 0
    for rid, r in r1.items():
        lost = r.outline.area - r0[rid].outline.area
        if lost > 1.0:
            tabbed += 1
            # верхній виступ: довжина × товщина обшивки
            assert lost == pytest.approx(fs.rib_tab_length * skin_t, rel=0.25), rid
            assert r.outline.bounds[1] == pytest.approx(r0[rid].outline.bounds[1], abs=1e-6)
    assert tabbed >= 3
    web1 = sum(q.outline.area for q in build_spar_web_parts(p1, w1))
    web0 = sum(q.outline.area for q in build_spar_web_parts(p0, w0))
    assert web1 - web0 > fs.spar_tab_length * skin_t


def test_upper_te_allowance_extends_upper_end_only(tmp_path):
    """Запас верху: верхній кінець розгортки далі від згину на стільки мм; нижній кінець і
    лінії скосу — на місці."""
    _, p1, w1 = build(tmp_path, "plain")
    _, p0, w0 = build(tmp_path, "allow", skin_te_allowance_upper=3)
    a, b = skins(p1, w1)["W1-SKIN-R"], skins(p0, w0)["W1-SKIN-R"]

    def ends(q):
        f0, n = fold_frame(q)
        ys = (np.asarray(q.outline.exterior.coords) - f0) @ n * lower_sign(q)
        bevels = sorted(
            float(np.mean((np.asarray(ln) - f0) @ n)) * lower_sign(q) for ln in q.engrave[1:3]
        )
        return float(ys.max()), float(ys.min()), bevels

    lo_a, up_a, bev_a = ends(a)
    lo_b, up_b, bev_b = ends(b)
    assert lo_b == pytest.approx(lo_a, abs=0.05)
    assert up_a - up_b == pytest.approx(3.0, abs=0.1)
    assert bev_b == pytest.approx(bev_a, abs=0.05)


def test_bend_kit_without_upper_tabs(tmp_path):
    from avia.parts2d.bend_kit import make_bend_kit

    _, project, wing = build(tmp_path, "kit", upper_tabs=False, skin_te_allowance_upper=3)
    kit = make_bend_kit(project, wing)
    holes = [Polygon(h) for h in kit.strip.outline.interiors]
    rib = [h for h in holes if h.bounds[3] - h.bounds[1] > h.bounds[2] - h.bounds[0]]
    assert len(rib) == 2 and len(holes) <= 3  # лише нижні: пази нервюр (і стінки, якщо є)
    assert kit.te_allowance == 3.0


def test_calibration_subtracts_upper_allowance(tmp_path):
    """Верхній кінець вийшов рівно на запас — глибина верху не змінюється."""
    from avia.calibration import calibrate
    from avia.sizing import run_sizing

    d, project, _ = build(tmp_path, "cal", skin_te_allowance_upper=3)
    (d / "calibration.yaml").write_text(
        yaml.safe_dump({"bend_tests": [{"delta": 3.0, "depth": 0.5}]}), encoding="utf-8"
    )
    project = load_project(d / "project.yaml")
    new, _ = calibrate(project, run_sizing(project, AirfoilLibrary.for_project(project)))
    assert new.settings.foam.skin_neutral_depth_upper == pytest.approx(0.5)
    # смужку вирізано без запасу — ті самі 3 мм уже зайва довжина
    (d / "calibration.yaml").write_text(
        yaml.safe_dump({"bend_tests": [{"delta": 3.0, "depth": 0.5, "te_allowance_upper": 0}]}),
        encoding="utf-8",
    )
    project = load_project(d / "project.yaml")
    new, _ = calibrate(project, run_sizing(project, AirfoilLibrary.for_project(project)))
    assert new.settings.foam.skin_neutral_depth_upper > 0.5
