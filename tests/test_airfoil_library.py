"""Профілі для малих Re у вбудованій бібліотеці (задача airfoil-search/01)."""

from importlib import resources

import numpy as np
import pytest

from avia.airfoil import AirfoilLibrary
from avia.airfoil.xfoil import PolarRequest, XfoilNotFound, compute_polar, find_xfoil

# довідкова товщина за UIUC, %
LOW_RE = {
    "sd7062": 14.0,
    "e205": 10.48,
    "e214": 11.1,
    "clarky": 11.7,
    "s3021": 9.47,
    "sd7032": 9.95,
    "e387": 9.07,
    "s4083": 8.0,
    "mh32": 8.7,
}


@pytest.mark.parametrize("name", list(LOW_RE))
def test_low_re_airfoils_in_library(name):
    lib = AirfoilLibrary()
    assert name in lib.available()
    af = lib.get(name)
    t, _ = af.max_thickness()
    assert t * 100 == pytest.approx(LOW_RE[name], abs=0.3)
    assert af.x.min() == pytest.approx(0) and af.x.max() == pytest.approx(1)
    camber = float(np.max((af.upper + af.lower) / 2))
    assert 0.01 < camber < 0.06


def test_sources_recorded():
    text = resources.files("avia.defaults").joinpath("airfoils", "SOURCES.md").read_text("utf-8")
    assert "m-selig.ae.illinois.edu" in text
    for name in LOW_RE:
        assert f"{name}.dat" in text


@pytest.mark.xfoil
@pytest.mark.parametrize("name", list(LOW_RE))
def test_low_re_polar(name, tmp_path):
    try:
        exe = find_xfoil()
    except XfoilNotFound:
        pytest.skip("XFOIL не встановлено")
    # S3021 при Re 40 000 XFOIL не сходиться (зависає) — перевіряємо на 60 000
    re_ = 60_000 if name == "s3021" else 40_000
    polar = compute_polar(
        AirfoilLibrary().get(name), PolarRequest(re=re_), cache_dir=tmp_path, xfoil=exe
    )
    assert len(polar) >= 15 and polar.cl_max()[0] > 0.5
