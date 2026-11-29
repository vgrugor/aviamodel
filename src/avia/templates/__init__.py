"""Шаблони нових проєктів (задача ui/06): ``avia new`` і «Новий проєкт» в інтерфейсі.

Шаблони — копії прикладів ``examples/foam800`` і ``examples/free800`` без рядка-підказки
схеми (тест стежить, щоб вони не розходилися). Бальзового шаблону немає.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path


@dataclass(frozen=True)
class Template:
    key: str
    title: str
    example: str
    """Приклад у ``examples/``, з якого зроблено шаблон."""


TEMPLATES: dict[str, Template] = {
    t.key: t
    for t in (
        Template("xps-rc", "XPS 80 см з керуванням (руль висоти й напрямку)", "foam800"),
        Template("xps-free", "XPS 80 см вільного польоту (без керування)", "free800"),
    )
}


class NewProjectError(ValueError):
    pass


def template_files(key: str) -> dict[str, str]:
    """Ім'я файлу → текст для шаблону ``key``."""
    root = resources.files("avia.templates").joinpath(key)
    return {
        p.name: p.read_text(encoding="utf-8") for p in root.iterdir() if p.name.endswith(".yaml")
    }


def create_project(dest: Path, key: str, name: str | None = None) -> Path:
    """Створити теку проєкту з шаблону; повертає шлях до project.yaml.

    Тека не має існувати (або має бути порожньою) — наявне не перезаписується. Назва
    моделі — ``name`` (інакше з шаблону). Поруч — схеми для редактора (``.avia/schema``) і
    підказки першим рядком кожного YAML."""
    import yaml

    from ..config import load_project
    from ..config.schema import FILES, add_modeline, schema_filename, write_schemas
    from ..ui.yamlio import dump_merged

    if key not in TEMPLATES:
        raise NewProjectError(f"невідомий шаблон '{key}'; є: {', '.join(TEMPLATES)}")
    dest = Path(dest).expanduser()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise NewProjectError(f"{dest} уже існує і не порожня — оберіть іншу теку")
    files = template_files(key)
    if name is not None and name.strip():
        data = yaml.safe_load(files["project.yaml"])
        data["name"] = name.strip()
        files["project.yaml"] = dump_merged(files["project.yaml"], data)
    dest.mkdir(parents=True, exist_ok=True)
    for fname, text in files.items():
        (dest / fname).write_text(text, encoding="utf-8")
    schema_dir = dest / ".avia" / "schema"
    write_schemas(schema_dir)
    for fkey in FILES:
        path = dest / f"{fkey}.yaml"
        if path.is_file():
            add_modeline(path, schema_dir / schema_filename(fkey))
    load_project(dest / "project.yaml")  # перевірка: шаблон має бути робочим
    return dest / "project.yaml"
