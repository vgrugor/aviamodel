"""Попередній перегляд листа DXF у SVG (задача ui/05) — без Pillow/matplotlib.

Наш експорт пише лише LWPOLYLINE на шарах SHEET (межа зони листа), CUT_OUTER, CUT_INNER
(різ) і ENGRAVE (гравіювання), тож перетворення пряме.
"""

from __future__ import annotations

from pathlib import Path

import ezdxf

STYLE = {
    "SHEET": 'stroke="#9a968c" stroke-dasharray="6 4"',
    "CUT_OUTER": 'stroke="#c0392b"',
    "CUT_INNER": 'stroke="#c0392b"',
    "ENGRAVE": 'stroke="#2f6db5"',
}


def dxf_to_svg(path: Path, fit_parts: bool = False) -> str:
    """``fit_parts`` — масштаб по деталях (різ і гравіювання), а не по всій зоні листа:
    для гребінок, що займають малу частину зони."""
    doc = ezdxf.readfile(path)
    paths: list[str] = []
    xs: list[float] = []
    ys: list[float] = []
    for e in doc.modelspace():
        if e.dxftype() != "LWPOLYLINE":
            continue
        pts = [(p[0], p[1]) for p in e.get_points("xy")]
        if not pts:
            continue
        if not (fit_parts and e.dxf.layer == "SHEET"):
            xs += [p[0] for p in pts]
            ys += [p[1] for p in pts]
        d = "M" + " L".join(f"{x:.2f},{-y:.2f}" for x, y in pts) + (" Z" if e.closed else "")
        style = STYLE.get(e.dxf.layer, 'stroke="#888"')
        paths.append(f'<path d="{d}" {style} fill="none" vector-effect="non-scaling-stroke"/>')
    if not xs:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"></svg>'
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    pad = 5.0
    vb = f"{x0 - pad:.1f} {-y1 - pad:.1f} {x1 - x0 + 2 * pad:.1f} {y1 - y0 + 2 * pad:.1f}"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" '
        f'preserveAspectRatio="xMidYMid meet">{"".join(paths)}</svg>'
    )
