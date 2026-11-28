import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.geometry import StationKind, StripRole, build_wing


def load(example_dir: Path, edit=None):
    p = example_dir / "project.yaml"
    if edit:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        edit(data)
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    project = load_project(p)
    return project, build_wing(project, AirfoilLibrary.for_project(project))


def test_station_kinds_and_ids(example_dir):
    project, w = load(example_dir)
    kinds = [s.kind for s in w.stations]
    assert kinds[0] is StationKind.root and kinds[-1] is StationKind.tip
    assert kinds.count(StationKind.brk) == len(project.spec.wing.panels) - 1
    assert [s.id for s in w.stations[:3]] == ["W-R00", "W-R01", "W-R02"]
    assert w.stations[0].quantity == 1 and all(s.quantity == 2 for s in w.stations[1:])
    assert [s.heavy for s in w.stations] == [
        k in (StationKind.root, StationKind.brk) for k in kinds
    ]


def test_no_gap_exceeds_pitch(example_dir):
    project, w = load(example_dir)
    pitch = project.settings.wing.rib_pitch_max
    s = np.array([st.s for st in w.stations])
    assert np.all(np.diff(s) <= pitch + 1e-9)
    assert np.all(np.diff(s) > 0.5 * pitch)  # і не надто густо
    assert s[-1] == pytest.approx(sum(p.length for p in w.panels))


def test_break_station_exactly_at_panel_joint(example_dir):
    _, w = load(example_dir)
    brk = [s for s in w.stations if s.kind is StationKind.brk]
    assert [b.y for b in brk] == pytest.approx([p.y1 for p in w.panels[:-1]])


def test_chord_and_twist_linear_within_panel(example_dir):
    project, w = load(example_dir)
    for p in w.panels:
        sts = [s for s in w.stations if p.y0 - 1e-9 <= s.y <= p.y1 + 1e-9]
        y = np.array([s.y for s in sts])
        for attr in ("chord", "twist_deg"):
            v = np.array([getattr(s, attr) for s in sts])
            fit = np.polyfit(y, v, 1)
            assert np.allclose(np.polyval(fit, y), v, atol=1e-9)
    assert w.stations[0].chord == project.spec.wing.root_chord
    assert w.stations[-1].twist_deg == project.spec.wing.panels[-1].twist_deg


def test_trailing_edge_straight_in_each_panel(example_dir):
    _, w = load(example_dir, lambda d: d["wing"]["panels"][1].update(sweep_deg=5))
    for p in w.panels:
        sts = [s for s in w.stations if p.y0 - 1e-9 <= s.y <= p.y1 + 1e-9]
        te = np.vstack([s.to_3d(np.array([s.chord, 0.0])) for s in sts])
        d = te - te[0]
        direction = d[-1] / np.linalg.norm(d[-1])
        off = d - np.outer(d @ direction, direction)
        assert np.abs(off).max() < 1e-9


def test_sweep_applies_to_quarter_chord_line(example_dir):
    _, w = load(example_dir, lambda d: d["wing"]["panels"][1].update(sweep_deg=10))
    p = w.panels[1]
    qc0 = p.x_le0 + 0.25 * p.chord0
    qc1 = p.x_le1 + 0.25 * p.chord1
    assert (qc1 - qc0) == pytest.approx((p.y1 - p.y0) * math.tan(math.radians(10)))


def test_dihedral_and_rib_planes(example_dir):
    _, w = load(example_dir)
    tip = w.panels[-1]
    assert tip.z(1.0) - tip.z0 == pytest.approx((tip.y1 - tip.y0) * math.tan(tip.gamma))
    root, brk = w.stations[0], next(s for s in w.stations if s.kind is StationKind.brk)
    assert root.e_n == pytest.approx([0, 0, 1])
    half = math.radians(0.5 * (w.panels[1].dihedral_deg - w.panels[0].dihedral_deg))
    assert brk.v_scale == pytest.approx(1 / math.cos(half))
    fill = next(s for s in w.stations if s.kind is StationKind.fill and s.panel == 1)
    assert fill.e_n == pytest.approx(w.panels[1].e_n)


def test_airfoil_interpolated_along_panel(example_dir):
    _, w = load(example_dir, lambda d: d["wing"]["panels"][1].update(tip_airfoil="ag38"))
    lib = AirfoilLibrary()
    t35, t38 = lib.get("ag35").max_thickness()[0], lib.get("ag38").max_thickness()[0]
    tip = w.stations[-1]
    assert tip.airfoil.max_thickness()[0] == pytest.approx(t38, abs=1e-4)
    mids = [s for s in w.stations if s.panel == 1 and 0.4 < s.t < 0.6]
    for s in mids:
        assert t38 < s.airfoil.max_thickness()[0] < t35


def test_spar_caps_inside_airfoil_under_sheeting(example_dir):
    project, w = load(example_dir)
    sheet = project.materials["balsa-1.5"].thickness.measured
    cap = project.materials[project.spec.wing.materials.spar_cap].section
    root = w.stations[0]
    top = next(m for m in w.members if m.id == "W1-spar_cap_top")
    bottom = next(m for m in w.members if m.id == "W1-spar_cap_bottom")
    af = root.airfoil
    x = w.spar_position
    upper = np.interp(x, af.x, af.upper) * root.chord
    lower = np.interp(x, af.x, af.lower) * root.chord
    # коренева нервюра в бісекторній (вертикальній) площині: висота × 1/cos Γ
    k = root.v_scale
    assert top.start[2] == pytest.approx((upper - sheet - cap.height / 2) * k, abs=1e-6)
    assert bottom.start[2] == pytest.approx((lower + sheet + cap.height / 2) * k, abs=1e-6)
    assert top.start[0] == pytest.approx(x * root.chord)


def test_members_per_panel_and_lengths(example_dir):
    _, w = load(example_dir)
    roles = {(m.panel, m.role) for m in w.members}
    assert len(roles) == 4 * len(w.panels)
    te = [m for m in w.members if m.role is StripRole.trailing_edge]
    for m, p in zip(te, w.panels, strict=True):
        assert m.length == pytest.approx(math.dist(m.start, m.end))
        assert m.length >= p.y1 - p.y0


def test_braces_at_each_dihedral_change(example_dir):
    _, w = load(example_dir)
    ys = [b.y for b in w.braces]
    assert ys == pytest.approx([0.0, w.panels[0].y1])
    assert w.braces[0].angle_deg == pytest.approx(2 * w.panels[0].dihedral_deg)
    assert w.braces[1].angle_deg == pytest.approx(
        w.panels[1].dihedral_deg - w.panels[0].dihedral_deg
    )


def test_no_brace_for_flat_root(example_dir):
    _, w = load(example_dir, lambda d: d["wing"]["panels"][0].update(dihedral_deg=0))
    assert [b.y for b in w.braces] == pytest.approx([w.panels[0].y1])


def test_long_strip_warning(example_dir):
    _, w = load(
        example_dir,
        lambda d: (
            d.update(span=2400)
            or d["wing"]["panels"][0].update(length=1100)
            or d["wing"]["panels"][1].update(length=100)
        ),
    )
    assert any("потрібен стик" in m for m in w.warnings)
