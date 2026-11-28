"""Еталон AVL для тестів (ADR-0003): геометрія з AircraftAero → .avl → Xnp, CLa."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from avia.aero import AircraftAero, LiftingSurface, planform


def find_avl() -> Path | None:
    env = os.environ.get("AVIA_AVL")
    if env and Path(env).is_file():
        return Path(env)
    w = shutil.which("avl")
    if w:
        return Path(w)
    local = Path.home() / ".local" / "bin" / "avl"
    return local if local.is_file() else None


def _surface(s: LiftingSurface, nchord: int = 10, nspan: int = 30) -> str:
    out = [
        "SURFACE",
        s.name,
        f"{nchord} 1.0 {nspan} -2.0",
        "YDUPLICATE",
        "0.0",
        "ANGLE",
        f"{s.incidence_deg:.4f}",
    ]
    for st in s.stations:
        out += ["SECTION", f"{st.x_le:.4f} {st.y:.4f} {st.z:.4f} {st.chord:.4f} {st.twist_deg:.4f}"]
    return "\n".join(out)


def avl_input(ac: AircraftAero) -> str:
    pw = planform(ac.wing)
    return "\n".join(
        [
            "avia",
            "0.0",
            "0 0 0.0",
            f"{pw.area:.4f} {pw.mac:.4f} {pw.span:.4f}",
            f"{ac.x_cg:.4f} 0.0 0.0",
            "0.0",
            _surface(ac.wing),
            _surface(ac.htail),
            "",
        ]
    )


def run_avl(ac: AircraftAero, workdir: Path, alpha_deg: float = 2.0) -> dict[str, float]:
    exe = find_avl()
    assert exe is not None
    (workdir / "ac.avl").write_text(avl_input(ac))
    cmds = f"LOAD ac.avl\nOPER\nA\nA {alpha_deg}\nX\nST st.txt\n\nQUIT\n"
    subprocess.run(
        [str(exe)],
        input=cmds,
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    text = (workdir / "st.txt").read_text()

    def num(pattern: str) -> float:
        m = re.search(pattern + r"\s*=\s*(-?[0-9.Ee+-]+)", text)
        assert m, f"{pattern} не знайдено у виводі AVL"
        return float(m.group(1))

    return {"Xnp": num("Xnp"), "CLa": num("CLa"), "CLtot": num("CLtot")}
