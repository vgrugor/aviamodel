"""``viewer.html``: локальний переглядач на three.js з вбудованою моделлю (ADR-0005).

Модель (``model.glb``) вбудовується в HTML як base64, тож сторінка відкривається
подвійним кліком з ``out/`` без сервера (браузер не дає ``fetch`` локальних файлів).
three.js підвантажується з CDN — перше відкриття потребує інтернету.
"""

from __future__ import annotations

import base64
import html
from importlib import resources
from pathlib import Path


def write_viewer(out: Path, glb: Path, title: str) -> Path:
    template = (
        resources.files("avia.export").joinpath("viewer_template.html").read_text(encoding="utf-8")
    )
    data = base64.b64encode(glb.read_bytes()).decode("ascii")
    page = template.replace("__TITLE__", html.escape(title)).replace("__GLB_BASE64__", data)
    path = out / "viewer.html"
    path.write_text(page, encoding="utf-8")
    return path
