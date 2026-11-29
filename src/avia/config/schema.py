"""JSON Schema вхідних файлів проєкту — для підказок у редакторі YAML і для форми
інтерфейсу (задача ui/01).

Схеми будуються з моделей pydantic: описи полів — з докстрінгів під полями
(``use_attribute_docstrings``), для налаштувань — ще й з коментарів у вбудованому
``defaults/settings.yaml``. ``settings.yaml`` проєкту лише перевизначає вбудоване
(злиття часткове), тож у його схемі всі поля необов'язкові, а вбудовані значення —
``default``.

Перехресні перевірки (сума панелей = половина розмаху тощо) у схему не входять — їх
робить програма під час завантаження.
"""

from __future__ import annotations

import copy
import re
from importlib import resources
from typing import Any

import yaml

from .models import CalibrationFile, ComponentsFile, MaterialsFile, ProjectSpec, Settings

DRAFT = "https://json-schema.org/draft/2020-12/schema"

FILES: dict[str, tuple[type, str]] = {
    # ключ → (модель, заголовок); файл схеми — <ключ>.schema.json
    "project": (ProjectSpec, "Проєкт Avia (project.yaml)"),
    "materials": (MaterialsFile, "Матеріали Avia (materials.yaml)"),
    "components": (ComponentsFile, "Компоненти Avia (components.yaml)"),
    "settings": (Settings, "Налаштування Avia (settings.yaml) — перевизначення вбудованих"),
    "calibration": (CalibrationFile, "Калібрування Avia (calibration.yaml)"),
}


def _defaults_text() -> str:
    return resources.files("avia.defaults").joinpath("settings.yaml").read_text(encoding="utf-8")


def settings_comments(text: str | None = None) -> dict[tuple[str, ...], str]:
    """Коментарі в кінці рядків ``defaults/settings.yaml`` за шляхом ключа."""
    text = _defaults_text() if text is None else text
    out: dict[tuple[str, ...], str] = {}
    stack: list[tuple[int, str]] = []
    for line in text.splitlines():
        m = re.match(r"^(\s*)([A-Za-z_][\w]*):(.*)$", line)
        if not m:
            continue
        indent, key, rest = len(m.group(1)), m.group(2), m.group(3)
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = (*[k for _, k in stack], key)
        stack.append((indent, key))
        # коментар — після « #» поза лапками (у значеннях лапок із # немає)
        c = re.search(r"\s#\s?(.*)$", rest)
        if c and c.group(1).strip():
            out[path] = c.group(1).strip()
    return out


def _resolve(schema: dict[str, Any], node: dict[str, Any]) -> dict[str, Any]:
    ref = node.get("$ref")
    if ref and ref.startswith("#/$defs/"):
        return schema["$defs"][ref.split("/")[-1]]
    return node


def _decorate_settings(schema: dict[str, Any]) -> None:
    """Усі поля необов'язкові; вбудовані значення — default; описи з коментарів."""
    defaults = yaml.safe_load(_defaults_text())
    comments = settings_comments()

    def walk(node: dict[str, Any], values: Any, path: tuple[str, ...]) -> None:
        node = _resolve(schema, node)
        node.pop("required", None)
        for key, prop in node.get("properties", {}).items():
            sub = path + (key,)
            if sub in comments and "description" not in prop:
                prop["description"] = comments[sub]
            value = values.get(key) if isinstance(values, dict) else None
            target = _resolve(schema, prop)
            if isinstance(value, dict) and "properties" in target:
                walk(prop, value, sub)
            elif value is not None:
                prop["default"] = value

    walk(schema, defaults, ())
    for d in schema.get("$defs", {}).values():
        d.pop("required", None)  # вкладені об'єкти теж — частково


def _strip_titles(node: Any) -> None:
    """Прибрати автоматичні англійські заголовки pydantic («Rib Pitch Max», назви класів):
    редактор показує їх замість українського опису."""
    if isinstance(node, dict):
        node.pop("title", None)
        d = node.get("description")
        if isinstance(d, str):
            # розмітка докстрінгів (``код``) — у підказці редактора й формі зайва
            node["description"] = re.sub(r"``([^`]+)``", r"\1", d)
        for v in node.values():
            _strip_titles(v)
    elif isinstance(node, list):
        for v in node:
            _strip_titles(v)


def build_schema(key: str) -> dict[str, Any]:
    model, title = FILES[key]
    schema = copy.deepcopy(model.model_json_schema())
    if key == "settings":
        _decorate_settings(schema)
    _strip_titles(schema)
    return {"$schema": DRAFT, "title": title, **{k: v for k, v in schema.items() if k != "title"}}


def all_schemas() -> dict[str, dict[str, Any]]:
    return {key: build_schema(key) for key in FILES}


def schema_filename(key: str) -> str:
    return f"{key}.schema.json"


MODELINE = "# yaml-language-server: $schema="


def write_schemas(out_dir) -> list:  # noqa: ANN001 — Path
    """Записати всі схеми в теку; повертає шляхи."""
    import json
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, schema in all_schemas().items():
        p = out / schema_filename(key)
        p.write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        paths.append(p)
    return paths


def add_modeline(yaml_path, schema_path) -> bool:  # noqa: ANN001 — Path
    """Додати першим рядком підказку схеми для редактора (yaml-language-server), якщо її
    ще немає; шлях — відносно YAML-файлу. Повертає True, якщо файл змінено."""
    import os
    from pathlib import Path

    yaml_path, schema_path = Path(yaml_path), Path(schema_path)
    text = yaml_path.read_text(encoding="utf-8")
    if text.lstrip().startswith(MODELINE):
        return False
    rel = os.path.relpath(schema_path, yaml_path.parent).replace(os.sep, "/")
    yaml_path.write_text(f"{MODELINE}{rel}\n{text}", encoding="utf-8")
    return True
