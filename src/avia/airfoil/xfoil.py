"""Запуск XFOIL як зовнішнього процесу (ADR-0004) і кеш поляр на диску.

XFOIL шукається так: змінна середовища ``AVIA_XFOIL`` → ``xfoil`` у PATH →
``~/.local/bin/xfoil``. Кеш: ``AVIA_CACHE_DIR`` або ``~/.cache/avia``, файли
``polars/<sha256>.json``; ключ охоплює координати профілю й усі параметри запуску.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .geometry import Airfoil
from .polar import Polar

CACHE_VERSION = 1
"""Збільшити, якщо змінюється спосіб запуску XFOIL або розбору результату."""


class XfoilError(RuntimeError):
    pass


class XfoilTimeout(XfoilError):
    """XFOIL не завершився за відведений час (зазвичай зациклився на одному Re)."""


RETRY_RE_FACTORS = (1.01, 0.99, 1.02, 0.98)
"""Якщо XFOIL зависає на певному Re, сусіднє Re (±1–2 %) зазвичай рахується за секунди:
зависання — особливість числового розв'язку саме на цьому Re, а не профілю."""


class XfoilNotFound(XfoilError):
    def __init__(self) -> None:
        super().__init__(
            "XFOIL не знайдено. Встановіть його (див. README, розділ «XFOIL») або вкажіть "
            "шлях у змінній середовища AVIA_XFOIL."
        )


@dataclass(frozen=True)
class PolarRequest:
    re: float
    mach: float = 0.0
    ncrit: float = 9.0
    alpha_min: float = -6.0
    alpha_max: float = 14.0
    alpha_step: float = 0.5
    iterations: int = 200
    panels: int = 200

    def __post_init__(self) -> None:
        if self.re <= 0:
            raise ValueError("Re має бути додатним")
        if not self.alpha_min < 0 < self.alpha_max:
            raise ValueError("діапазон α має містити 0 (розгін іде від 0 в обидва боки)")
        if self.alpha_step <= 0:
            raise ValueError("крок α має бути додатним")


def find_xfoil() -> Path:
    env = os.environ.get("AVIA_XFOIL")
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p
        raise XfoilNotFound()
    which = shutil.which("xfoil")
    if which:
        return Path(which)
    local = Path.home() / ".local" / "bin" / "xfoil"
    if local.is_file():
        return local
    raise XfoilNotFound()


def default_cache_dir() -> Path:
    env = os.environ.get("AVIA_CACHE_DIR")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "avia"


def cache_key(airfoil: Airfoil, req: PolarRequest) -> str:
    h = hashlib.sha256()
    h.update(f"v{CACHE_VERSION}".encode())
    h.update(np.round(airfoil.loop(), 7).tobytes())
    h.update(json.dumps(asdict(req), sort_keys=True).encode())
    return h.hexdigest()


def compute_polar(
    airfoil: Airfoil,
    req: PolarRequest,
    *,
    cache_dir: Path | None = None,
    xfoil: Path | None = None,
    timeout: float = 120.0,
) -> Polar:
    """Поляра з кешу або з XFOIL. Точки, що не збіглися, просто відсутні.

    Якщо XFOIL зависає, рахує на Re, зсунутому на ±1–2 % (``RETRY_RE_FACTORS``), і кешує
    результат під початковим Re, щоб наступні запуски не чекали знову."""
    cache = (cache_dir or default_cache_dir()) / "polars"
    path = cache / f"{cache_key(airfoil, req)}.json"
    if path.is_file():
        return Polar.from_dict(json.loads(path.read_text(encoding="utf-8")))

    exe = xfoil or find_xfoil()
    try:
        polar = run_xfoil(airfoil, req, exe, timeout)
    except XfoilTimeout as first:
        for f in RETRY_RE_FACTORS:
            try:
                polar = run_xfoil(airfoil, replace(req, re=req.re * f), exe, timeout)
                break
            except XfoilTimeout:
                continue
        else:
            raise XfoilTimeout(
                f"{first} — і на Re ±1–2 % від {req.re:g} теж; збільшіть aero.xfoil_timeout "
                "або змініть sizing.re_step"
            ) from first
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(polar.to_dict()), encoding="utf-8")
    tmp.replace(path)
    return polar


def xfoil_script(req: PolarRequest, coords: str, polar_file: str) -> str:
    """Команди для stdin XFOIL. Розгін від 0 вгору, потім (після INIT) від 0 вниз."""
    lines = [
        "PLOP",
        "G F",  # без графіки
        "",
        f"LOAD {coords}",
        "PPAR",
        f"N {req.panels}",
        "",
        "",
        "OPER",
        f"VISC {req.re:.0f}",
        f"MACH {req.mach:g}",
        "VPAR",
        f"N {req.ncrit:g}",
        "",
        f"ITER {req.iterations}",
        "PACC",
        polar_file,
        "",
        f"ASEQ 0 {req.alpha_max:g} {req.alpha_step:g}",
        "INIT",
        f"ASEQ {-req.alpha_step:g} {req.alpha_min:g} {-req.alpha_step:g}",
        "PACC",
        "",
        "QUIT",
    ]
    return "\n".join(lines) + "\n"


def run_xfoil(airfoil: Airfoil, req: PolarRequest, exe: Path, timeout: float = 120.0) -> Polar:
    with tempfile.TemporaryDirectory(prefix="avia-xfoil-") as tmp:
        d = Path(tmp)
        coords = d / "af.dat"
        coords.write_text(
            "AVIA\n" + "\n".join(f"{x:.7f} {y:.7f}" for x, y in airfoil.loop()) + "\n",
            encoding="ascii",
        )
        polar_file = d / "polar.txt"
        try:
            proc = subprocess.run(
                [str(exe)],
                input=xfoil_script(req, coords.name, polar_file.name),
                cwd=d,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            raise XfoilTimeout(
                f"XFOIL не завершився за {timeout:g} с ({airfoil.name}, Re={req.re:g})"
            ) from e
        except OSError as e:
            raise XfoilError(f"не вдалося запустити XFOIL ({exe}): {e}") from e
        if not polar_file.is_file():
            tail = "\n".join(proc.stdout.splitlines()[-15:])
            raise XfoilError(
                f"XFOIL не створив файл поляри ({airfoil.name}). Кінець виводу:\n{tail}"
            )
        polar = parse_polar_file(
            polar_file.read_text(encoding="ascii", errors="replace"), airfoil.name, req
        )
    if len(polar) < 5:
        raise XfoilError(
            f"XFOIL збігся лише в {len(polar)} точках ({airfoil.name}, Re={req.re:g}) — "
            "перевірте профіль або параметри"
        )
    return polar


def parse_polar_file(text: str, name: str, req: PolarRequest) -> Polar:
    """Таблиця після рядка з дефісами: alpha CL CD CDp CM Top_Xtr Bot_Xtr."""
    rows: list[list[float]] = []
    started = False
    for line in text.splitlines():
        if not started:
            started = line.strip().startswith("------")
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            rows.append([float(p) for p in parts[:5]])
        except ValueError:
            continue
    data = np.array(rows, dtype=float).reshape(-1, 5)
    if len(data):
        # сортування за α і видалення дублікатів (α = 0 може з'явитися двічі)
        data = data[np.argsort(data[:, 0], kind="stable")]
        keep = np.concatenate([[True], np.diff(data[:, 0]) > 1e-6])
        data = data[keep]
    return Polar(name, req.re, req.mach, req.ncrit, data[:, 0], data[:, 1], data[:, 2], data[:, 4])
