"""Розподіл деталей за групами складання (задача grouped-nesting/01)."""

from collections import Counter
from pathlib import Path

import pytest

from avia.airfoil import AirfoilLibrary
from avia.config import load_project
from avia.nesting.groups import assign_groups, group_order
from avia.sizing import assemble

ROOT = Path(__file__).parent.parent


def build(example):
    p = load_project(ROOT / "examples" / example / "project.yaml")
    asm = assemble(p, AirfoilLibrary.for_project(p), 7.6, 2.5)
    return asm, assign_groups(asm)


@pytest.fixture(scope="module")
def free():
    return build("free800")


def ids(groups, name):
    return Counter({q.id: q.quantity for q in groups[name]})


def test_every_copy_in_exactly_one_group(free):
    asm, groups = free
    total = Counter()
    for parts in groups.values():
        for q in parts:
            total[q.id] += q.quantity
    assert total == Counter({q.id: q.quantity for q in asm.parts()})


def test_foam_groups(free):
    _, groups = free
    assert sorted(groups, key=group_order) == ["W1-R", "W1-L", "W2-R", "W2-L", "T", "F"]
    for side in ("R", "L"):
        w1, w2 = ids(groups, f"W1-{side}"), ids(groups, f"W2-{side}")
        assert w1[f"W1-SKIN-{side}"] == 1 and w2[f"W2-SKIN-{side}"] == 1
        # торцеві нервюри розрізані ключем на N і T
        for k in "NT":
            assert w1["W-R00" + k] == 1  # подвійна коренева — по одній на половину
            assert w1["W-R05" + k] == 1 and w2["W-R05" + k] == 1  # зламу — внутр. й зовн.
        # ключі: кореневий (2 шари) — у W1-R, зламу — у W1 кожної половини
        assert w1["W-KEY2"] == 2 and "W-KEY2" not in w2  # два шари на половину
        assert (w1.get("W-KEY0", 0) == 2) == (side == "R")
        assert w1["W-R01"] == 1 and w2["W-R08"] == 1 and "W-R08" not in w1
    assert set(ids(groups, "T")) == {"T-STAB", "T-FIN"}
    assert all(q.id.startswith("F-") for q in groups["F"])


def test_web_modules_go_to_their_group(free):
    """Стінка ріжеться по модулях панелей — кожна частина у групу свого модуля."""
    asm, groups = free
    where = {q.id: g for g, parts in groups.items() for q in parts if "-WEB-" in q.id}
    assert set(where) == {q.id for q in asm.sheeting if "-WEB-" in q.id}
    for pid, g in where.items():
        n, side = pid[1], pid.split("-WEB-")[1][0]
        assert g == f"W{n}-{side}", pid
        q = next(q for q in asm.sheeting if q.id == pid)
        pan = asm.wing.panels[int(n) - 1]
        ymid = abs(q.outline.centroid.x)
        assert pan.y0 <= ymid <= pan.y1, pid


def test_built_up_wing_is_one_group():
    _, groups = build("glider")
    assert set(groups) == {"W", "T", "F"}
