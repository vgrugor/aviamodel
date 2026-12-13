import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from avia.airfoil import (
    AirfoilLibrary,
    Polar,
    PolarRequest,
    XfoilError,
    XfoilNotFound,
    compute_polar,
    naca4,
)
from avia.airfoil.xfoil import cache_key, find_xfoil, parse_polar_file, xfoil_script

DATA = Path(__file__).parent / "data"
LIB = AirfoilLibrary()
REQ = PolarRequest(re=100_000)


@pytest.fixture
def fake_xfoil(tmp_path: Path, monkeypatch) -> Path:
    """Обгортка, що запускає fake_xfoil.py поточним інтерпретатором."""
    exe = tmp_path / "xfoil"
    exe.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{DATA / 'fake_xfoil.py'}' \"$@\"\n")
    exe.chmod(0o755)
    log = tmp_path / "xfoil.log"
    monkeypatch.setenv("FAKE_XFOIL_LOG", str(log))
    return exe


def runs(tmp_path: Path) -> int:
    log = tmp_path / "xfoil.log"
    return log.read_text(encoding="utf-8").count("=====") if log.exists() else 0


def test_parse_sample():
    p = parse_polar_file((DATA / "xfoil_polar_sample.txt").read_text(), "x", REQ)
    assert np.all(np.diff(p.alpha) > 0)  # відсортовано, без дубля α=0
    assert 5.5 not in p.alpha  # пропущена точка лишається пропущеною
    assert len(p) == 39


def test_polar_characteristics():
    p = parse_polar_file((DATA / "xfoil_polar_sample.txt").read_text(), "x", REQ)
    clmax, a = p.cl_max()
    assert clmax == pytest.approx(1.2) and a == pytest.approx(9.0)
    assert p.alpha_zero_lift() == pytest.approx(-3.0, abs=1e-6)
    assert p.cl_alpha() == pytest.approx(0.1 * 180 / np.pi, rel=1e-6)
    cdmin, cl_at = p.cd_min()
    assert cdmin == pytest.approx(0.010, abs=1e-5) and cl_at == pytest.approx(0.5)
    alpha, cd, cm = p.at_cl(0.6)
    assert alpha == pytest.approx(3.0) and cd == pytest.approx(0.01008, abs=1e-5)
    with pytest.raises(ValueError):
        p.at_cl(1.5)


def test_roundtrip_dict():
    p = parse_polar_file((DATA / "xfoil_polar_sample.txt").read_text(), "x", REQ)
    q = Polar.from_dict(p.to_dict())
    assert np.array_equal(p.cl, q.cl) and q.re == p.re


def test_script_contains_parameters():
    s = xfoil_script(
        PolarRequest(re=123_456, ncrit=7, alpha_min=-4, alpha_max=10), "a.dat", "p.txt"
    )
    lines = s.splitlines()
    assert "VISC 123456" in lines and "N 7" in lines
    assert "ASEQ 0 10 0.5" in lines and "ASEQ -0.5 -4 -0.5" in lines
    assert lines[lines.index("PACC") + 1] == "p.txt"
    assert lines[-1] == "QUIT"


def test_request_validation():
    with pytest.raises(ValueError):
        PolarRequest(re=0)
    with pytest.raises(ValueError):
        PolarRequest(re=1e5, alpha_min=2, alpha_max=10)


def test_compute_uses_cache(tmp_path: Path, fake_xfoil: Path):
    af = LIB.get("sd7037")
    p1 = compute_polar(af, REQ, cache_dir=tmp_path / "c", xfoil=fake_xfoil)
    p2 = compute_polar(af, REQ, cache_dir=tmp_path / "c", xfoil=fake_xfoil)
    assert runs(tmp_path) == 1
    assert np.array_equal(p1.cl, p2.cl)
    # інший Re — інший ключ, новий запуск
    compute_polar(af, PolarRequest(re=200_000), cache_dir=tmp_path / "c", xfoil=fake_xfoil)
    assert runs(tmp_path) == 2


def test_hang_retries_nearby_re_and_caches_under_original(
    tmp_path: Path, fake_xfoil: Path, monkeypatch
):
    monkeypatch.setenv("FAKE_XFOIL_HANG_RE", "100000,101000")
    af, c = LIB.get("sd7037"), tmp_path / "c"
    compute_polar(af, REQ, cache_dir=c, xfoil=fake_xfoil, timeout=2)
    log = (tmp_path / "xfoil.log").read_text(encoding="utf-8")
    assert "VISC 99000" in log  # 100k і 101k зависли, 99k порахувалось
    assert list(c.rglob("*.json")) == [c / "polars" / f"{cache_key(af, REQ)}.json"]
    n = runs(tmp_path)
    compute_polar(af, REQ, cache_dir=c, xfoil=fake_xfoil, timeout=2)
    assert runs(tmp_path) == n  # удруге — з кешу, без очікування


def test_hang_everywhere_is_error(tmp_path: Path, fake_xfoil: Path, monkeypatch):
    monkeypatch.setenv("FAKE_XFOIL_HANG_RE", "100000,101000,99000,102000,98000")
    with pytest.raises(XfoilError, match="±1–2 %"):
        compute_polar(LIB.get("sd7037"), REQ, cache_dir=tmp_path / "c", xfoil=fake_xfoil, timeout=1)
    assert not list((tmp_path / "c").rglob("*.json"))


def test_cache_key_depends_on_geometry_and_params():
    a, b = LIB.get("ag35"), LIB.get("ag36")
    assert cache_key(a, REQ) != cache_key(b, REQ)
    assert cache_key(a, REQ) != cache_key(a, PolarRequest(re=100_000, ncrit=7))
    assert cache_key(a, REQ) == cache_key(LIB.get("AG35"), PolarRequest(re=100_000))


def test_no_output_is_error(tmp_path: Path, fake_xfoil: Path, monkeypatch):
    monkeypatch.setenv("FAKE_XFOIL_NO_OUTPUT", "1")
    with pytest.raises(XfoilError, match="не створив файл поляри"):
        compute_polar(LIB.get("sd7037"), REQ, cache_dir=tmp_path / "c", xfoil=fake_xfoil)
    assert not list((tmp_path / "c").rglob("*.json"))  # помилка не кешується


def test_xfoil_not_found(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AVIA_XFOIL", str(tmp_path / "nope"))
    with pytest.raises(XfoilNotFound, match="README"):
        find_xfoil()


def _real_xfoil() -> Path:
    if os.environ.get("FAKE_XFOIL_LOG"):
        pytest.skip("підробний XFOIL")
    try:
        return find_xfoil()
    except XfoilNotFound:
        pytest.skip("XFOIL не встановлено")


@pytest.mark.xfoil
def test_real_xfoil_normalization_does_not_change_polar(tmp_path: Path):
    """Наша нормалізація й перерозбиття SD7037 дають ту саму поляру, що й сирі
    координати UIUC, подані в XFOIL напряму."""
    exe = _real_xfoil()
    req = PolarRequest(re=100_000, alpha_min=-2, alpha_max=6, alpha_step=1)
    ours = compute_polar(LIB.get("sd7037"), req, cache_dir=tmp_path, xfoil=exe)

    raw_src = Path(__file__).parents[1] / "src/avia/defaults/airfoils/sd7037.dat"
    (tmp_path / "raw.dat").write_text(raw_src.read_text())
    subprocess.run(
        [str(exe)],
        input=xfoil_script(req, "raw.dat", "raw.txt"),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    raw = parse_polar_file((tmp_path / "raw.txt").read_text(), "raw", req)
    common = np.intersect1d(ours.alpha, raw.alpha)
    assert len(common) >= 6
    pick = lambda p: np.isin(p.alpha, common)  # noqa: E731
    assert np.allclose(ours.cl[pick(ours)], raw.cl[pick(raw)], atol=0.02)
    assert np.allclose(ours.cd[pick(ours)], raw.cd[pick(raw)], rtol=0.05)


@pytest.mark.xfoil
def test_real_xfoil_physical_sanity(tmp_path: Path):
    """Межі навмисно широкі: це перевірка, що XFOIL зібрано й запущено правильно,
    а не еталон. NACA 0012 при Re = 10⁶: CL(0) = 0, CM(0) ≈ 0, CD(0) у межах
    0.004–0.007 (тонкий симетричний профіль, перехід вільний)."""
    exe = _real_xfoil()
    p = compute_polar(naca4("0012"), PolarRequest(re=1_000_000), cache_dir=tmp_path, xfoil=exe)
    i0 = int(np.argmin(np.abs(p.alpha)))
    assert p.alpha[i0] == 0
    assert abs(p.cl[i0]) < 0.005 and abs(p.cm[i0]) < 0.005
    assert 0.004 < p.cd[i0] < 0.007
    # біля 2π; XFOIL при Re = 10⁶ дає трохи більше через перехід, що зсувається з α
    assert 5.5 < p.cl_alpha() < 7.5

    s = compute_polar(LIB.get("sd7037"), REQ, cache_dir=tmp_path, xfoil=exe)
    assert s.alpha_zero_lift() < 0  # профіль з кривизною
    assert 1.0 < s.cl_max()[0] < 1.5
