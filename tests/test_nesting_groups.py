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
        assert w1["W-R00"] == 1  # подвійна коренева — по одній на половину
        assert w1["W-R05"] == 1 and w2["W-R05"] == 1  # подвійна зламу — внутрішня й зовнішня
        assert w1["W-R01"] == 1 and w2["W-R08"] == 1 and "W-R08" not in w1
    assert set(ids(groups, "T")) == {"T-STAB", "T-FIN"}
    assert all(q.id.startswith("F-") for q in groups["F"])


def test_web_pieces_go_where_most_of_their_length_is(free):
    asm, groups = free
    where = {q.id: g for g, parts in groups.items() for q in parts if q.id.startswith("W-WEB")}
    assert set(where) == {q.id for q in asm.sheeting if q.id.startswith("W-WEB")}
    for q in asm.sheeting:
        if not q.id.startswith("W-WEB"):
            continue
        y0, y1 = q.outline.bounds[0], q.outline.bounds[2]
        spans = {}
        for p in asm.wing.panels:
            spans[f"W{p.index + 1}-R"] = max(0, min(y1, p.y1) - max(y0, p.y0))
            spans[f"W{p.index + 1}-L"] = max(0, min(y1, -p.y0) - max(y0, -p.y1))
        assert where[q.id] == max(spans, key=spans.get), q.id


def test_built_up_wing_is_one_group():
    _, groups = build("glider")
    assert set(groups) == {"W", "T", "F"}
