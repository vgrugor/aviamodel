"""Збереження даних форми у YAML без втрати коментарів (задача ui/04).

Файл читається ``ruamel.yaml`` у режимі «туди й назад» (коментарі, порядок ключів, форма
запису — ``{length: 250, …}``, ``0.30``), і в цій структурі змінюються лише значення, що
справді відрізняються від нових; нові ключі додаються в кінець, зниклі — прибираються.
Тож збереження без змін не змінює файл узагалі, а зміна одного поля — лише його рядок.
"""

from __future__ import annotations

import difflib
import io
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq


def _yaml() -> YAML:
    y = YAML()  # round-trip
    y.preserve_quotes = True
    y.width = 4096  # не переносити довгі рядки
    y.indent(mapping=2, sequence=4, offset=2)
    return y


def _same(a: Any, b: Any) -> bool:
    """Рівність значень без різниці 3 / 3.0, але bool окремо від чисел."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return float(a) == float(b)
    return type(a) is type(b) and a == b


def _merge(node: Any, new: Any) -> Any:
    """Оновити ruamel-вузол ``node`` до значення ``new``; повертає вузол для запису."""
    if isinstance(node, CommentedMap) and isinstance(new, dict):
        for key in [k for k in node if k not in new]:
            del node[key]
        for key, value in new.items():
            if key in node:
                merged = _merge(node[key], value)
                if merged is not node[key]:
                    node[key] = merged
            else:
                node[key] = value
        return node
    if isinstance(node, CommentedSeq) and isinstance(new, list):
        while len(node) > len(new):
            node.pop()
        for i, value in enumerate(new):
            if i < len(node):
                merged = _merge(node[i], value)
                if merged is not node[i]:
                    node[i] = merged
            else:
                node.append(value)
        return node
    if isinstance(node, dict | list) or isinstance(new, dict | list):
        return new  # змінився тип вузла — замінити цілком
    return node if _same(node, new) else new


def _dump(doc: Any) -> str:
    buf = io.StringIO()
    _yaml().dump(doc, buf)
    return buf.getvalue()


def dump_merged(original_text: str | None, new: Any) -> str:
    """Текст YAML: ``original_text`` з оновленими значеннями (або новий файл).

    ruamel зберігає коментарі й форму запису, але прибирає вирівнювальні пробіли всередині
    рядків (``{x: -80,  top: 14}``). Тож у результат ідуть лише рядки, що змінилися між
    «перезаписаним без змін» і «перезаписаним з новими даними»; решта — дослівно з
    оригіналу."""
    if original_text is None or not original_text.strip():
        return _dump(new)
    y = _yaml()
    doc = y.load(original_text)
    if doc is None:
        return _dump(new)
    base = _dump(y.load(original_text))
    out = _dump(_merge(doc, new))
    orig_lines = original_text.splitlines(keepends=True)
    base_lines = base.splitlines(keepends=True)
    if len(orig_lines) != len(base_lines):
        return out  # ruamel переформатував більше, ніж пробіли в рядках — без латання
    new_lines = out.splitlines(keepends=True)
    result: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        a=base_lines, b=new_lines, autojunk=False
    ).get_opcodes():
        result += orig_lines[i1:i2] if tag == "equal" else new_lines[j1:j2]
    return "".join(result)


def save_yaml(path: Path, new: Any) -> bool:
    """Записати ``new`` у ``path``, зберігши коментарі; True — файл змінено."""
    path = Path(path)
    original = path.read_text(encoding="utf-8") if path.is_file() else None
    text = dump_merged(original, new)
    if original is not None:
        # без змін даних — файл не чіпаємо (навіть якщо ruamel відформатував би інакше)
        if _same_data(original, new):
            return False
        if text == original:
            return False
    path.write_text(text, encoding="utf-8")
    return True


def _same_data(original_text: str, new: Any) -> bool:
    import yaml as pyyaml

    old = pyyaml.safe_load(original_text)
    return _deep_same(old if old is not None else {}, new)


def _deep_same(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_deep_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_deep_same(x, y) for x, y in zip(a, b, strict=True))
    return _same(a, b)
