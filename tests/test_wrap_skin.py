from pathlib import Path

import numpy as np
import pytest
import yaml
from foam_support import make_foam_project
from shapely import affinity

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import build_wing
from avia.parts2d import build_sheeting_parts
from avia.parts2d.wrap_skin import N_SIDE, panel_stations, wrap_curve


def build(d: Path, airfoil: str = "naca2412"):
    p = make_foam_project(d)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    data["wing"]["root_airfoil"] = airfoil
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    return project, wing, {q.id: q for q in build_sheeting_parts(project, wing)}


@pytest.fixture
def skins(example_dir):
    return build(example_dir)


def length(pts: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def test_one_mirrored_pair_per_panel(skins):
    project, wing, parts = skins
    assert set(parts) == {"W1-SKIN-R", "W1-SKIN-L", "W2-SKIN-R", "W2-SKIN-L"}
    for q in parts.values():
        assert q.quantity == 1 and q.material == "xps-3" and not q.warnings
    r, left = parts["W2-SKIN-R"].outline, parts["W2-SKIN-L"].outline
    assert r.area == pytest.approx(left.area)
    mirrored = affinity.scale(r, -1, 1, origin=(0, 0))
    mirrored = affinity.translate(mirrored, -mirrored.bounds[0], 0)
    assert mirrored.symmetric_difference(left).area < 1e-6 * r.area
    assert r.symmetric_difference(left).area > 0.01 * r.area  # саме дзеркало, не копія


def test_developed_width_is_outer_contour_length(skins):
    project, wing, parts = skins
    root = panel_stations(wing, 0)[0]
    contour = length(wrap_curve(root))
    af = root.airfoil
    exact = length(np.column_stack([af.x, af.upper]) * root.chord) + length(
        np.column_stack([af.x, af.lower]) * root.chord
    )
    assert contour == pytest.approx(exact, rel=0.01)
    # площа розгортки = середній контур × довжина панелі (конус)
    tip = panel_stations(wing, 0)[-1]
    expected = 0.5 * (contour + length(wrap_curve(tip))) * wing.panels[0].length
    assert parts["W1-SKIN-R"].outline.area == pytest.approx(expected, rel=0.01)


def test_fold_and_bevel_lines(skins):
    project, wing, parts = skins
    glue = project.settings.foam.te_glue_width
    q = parts["W1-SKIN-R"]
    fold, bevel = q.engrave[0], q.engrave[1]
    root = panel_stations(wing, 0)[0]
    curve = wrap_curve(root)
    lower_len = length(curve[:N_SIDE])
    total = length(curve)
    # на кореневому краї розгортки: згин — на довжині нижньої поверхні, скіс — за glue до кінця
    _, miny, _, maxy = q.outline.bounds
    span = maxy - miny
    assert span == pytest.approx(total, rel=0.02)
    # верхня ЗК — той край, біля якого лінія скосу; згин — за довжину нижньої поверхні
    # від протилежного краю (розгортка може бути віддзеркалена, щоб показати внутрішній бік)
    near_top = maxy - max(bevel[:, 1]) < min(bevel[:, 1]) - miny
    if near_top:
        assert maxy - max(bevel[:, 1]) == pytest.approx(glue, abs=1.5)
        assert fold[0, 1] - miny == pytest.approx(lower_len, rel=0.03)  # кореневий кінець
    else:
        assert min(bevel[:, 1]) - miny == pytest.approx(glue, abs=1.5)
        assert maxy - fold[0, 1] == pytest.approx(lower_len, rel=0.03)


def test_built_up_keeps_dbox(example_dir):
    project = load_project(example_dir / "project.yaml")
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    ids = {q.id for q in build_sheeting_parts(project, wing)}
    assert ids == {"W1-SKT", "W1-SKB", "W2-SKT", "W2-SKB"}
