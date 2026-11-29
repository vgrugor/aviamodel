"""Завантаження й валідація файлів проєкту з людськими повідомленнями про помилки."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from .models import (
    CalibrationFile,
    Component,
    ComponentKind,
    ComponentsFile,
    Material,
    MaterialsFile,
    ProjectSpec,
    RodMaterial,
    Settings,
    SheetMaterial,
    StripMaterial,
)


@dataclass(frozen=True)
class Issue:
    file: str
    path: str
    message: str

    def __str__(self) -> str:
        where = f"{self.file}: {self.path}" if self.path else self.file
        return f"{where}: {self.message}"


class ConfigError(Exception):
    """Одна або кілька помилок у вхідних файлах."""

    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("\n".join(str(i) for i in issues))


@dataclass(frozen=True)
class Project:
    """Повністю завантажений і перевірений проєкт."""

    spec: ProjectSpec
    settings: Settings
    materials: dict[str, Material]
    components: dict[str, Component]
    base_dir: Path
    calibration: CalibrationFile | None = None
    """Фактичні виміри (calibration.yaml), якщо є."""


# ------------------------------------------------------------------ helpers

_DISCRIMINATORS = {"sheet", "strip", "rod"}


def _format_loc(loc: tuple[Any, ...]) -> str:
    out = ""
    prev: Any = None
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        elif isinstance(prev, int) and part in _DISCRIMINATORS:
            pass  # тег дискримінованого union — шум для користувача
        else:
            out += f".{part}" if out else str(part)
        prev = part
    return out


def _format_message(err: dict[str, Any]) -> str:
    t = err["type"]
    ctx = err.get("ctx") or {}
    match t:
        case "missing":
            return "обов'язкове поле відсутнє"
        case "extra_forbidden":
            return "невідоме поле (перевірте назву)"
        case "float_parsing" | "float_type" | "int_parsing" | "int_type":
            return f"очікується число, отримано {err.get('input')!r}"
        case "int_from_float":
            return "очікується ціле число"
        case "bool_parsing" | "bool_type":
            return "очікується true або false"
        case "string_type":
            return "очікується рядок"
        case "list_type":
            return "очікується список"
        case "model_type" | "dict_type":
            return "очікується вкладений об'єкт (ключ: значення)"
        case "greater_than":
            return f"має бути більше за {ctx['gt']}"
        case "greater_than_equal":
            return f"має бути не менше за {ctx['ge']}"
        case "less_than":
            return f"має бути менше за {ctx['lt']}"
        case "less_than_equal":
            return f"має бути не більше за {ctx['le']}"
        case "too_short":
            return f"замало елементів (мінімум {ctx.get('min_length')})"
        case "too_long":
            return f"забагато елементів (максимум {ctx.get('max_length')})"
        case "string_too_short":
            return "рядок не може бути порожнім"
        case "literal_error" | "enum":
            return f"допустимі значення: {ctx.get('expected')}"
        case "union_tag_invalid":
            return f"stock має бути одним із: {ctx.get('expected_tags')}"
        case "union_tag_not_found":
            return "не вказано stock (sheet, strip або rod)"
        case "value_error" | "assertion_error":
            return str(ctx.get("error", err["msg"]))
        case _:
            return err["msg"]


def _validate[M: BaseModel](model: type[M], data: Any, file: str) -> M:
    try:
        return model.model_validate(data)
    except ValidationError as e:
        raise ConfigError(
            [Issue(file, _format_loc(err["loc"]), _format_message(err)) for err in e.errors()]
        ) from None


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise ConfigError([Issue(str(path), "", "файл не знайдено")])
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f"рядок {mark.line + 1}, стовпець {mark.column + 1}" if mark else ""
        problem = getattr(e, "problem", None) or str(e)
        raise ConfigError(
            [Issue(str(path), where, f"синтаксична помилка YAML: {problem}")]
        ) from None
    if data is None:
        raise ConfigError([Issue(str(path), "", "файл порожній")])
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def default_settings_data() -> dict[str, Any]:
    text = resources.files("avia.defaults").joinpath("settings.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


# ------------------------------------------------------------------ loaders


def load_settings(path: Path | None = None) -> Settings:
    """Вбудовані налаштування, перевизначені файлом ``path`` (часткове злиття)."""
    data = default_settings_data()
    name = "settings (вбудовані)"
    if path is not None and path.is_file():
        user = _read_yaml(path)
        if not isinstance(user, dict):
            raise ConfigError([Issue(str(path), "", "очікується об'єкт верхнього рівня")])
        data = _deep_merge(data, user)
        name = str(path)
    return _validate(Settings, data, name)


def load_materials(path: Path) -> dict[str, Material]:
    parsed = _validate(MaterialsFile, _read_yaml(path), str(path))
    return _index_unique(parsed.materials, str(path), "materials")


def load_components(path: Path) -> dict[str, Component]:
    parsed = _validate(ComponentsFile, _read_yaml(path), str(path))
    return _index_unique(parsed.components, str(path), "components")


def _index_unique[T: Material | Component](items: list[T], file: str, key: str) -> dict[str, T]:
    out: dict[str, T] = {}
    issues = []
    for i, item in enumerate(items):
        if item.id in out:
            issues.append(Issue(file, f"{key}[{i}].id", f"повторюваний id '{item.id}'"))
        out[item.id] = item
    if issues:
        raise ConfigError(issues)
    return out


_MATERIAL_ROLES: dict[str, tuple[type, ...]] = {
    # роль у project.yaml → дозволені форми матеріалу
    "wing.materials.rib": (SheetMaterial,),
    "wing.materials.heavy_rib": (SheetMaterial,),
    "wing.materials.spar_cap": (StripMaterial,),
    "wing.materials.shear_web": (SheetMaterial,),
    "wing.materials.leading_edge": (StripMaterial,),
    "wing.materials.trailing_edge": (StripMaterial,),
    "wing.materials.sheeting": (SheetMaterial,),
    "wing.materials.dihedral_brace": (SheetMaterial,),
    "fuselage.materials.side": (SheetMaterial,),
    "fuselage.materials.former": (SheetMaterial,),
    "fuselage.materials.doubler": (SheetMaterial,),
    "fuselage.materials.bottom": (SheetMaterial,),
    "fuselage.materials.deck": (SheetMaterial,),
    "tail.materials.stabilizer": (SheetMaterial,),
    "tail.materials.fin": (SheetMaterial,),
    "tail.materials.horn": (SheetMaterial,),
    "tail.materials.servo_mount": (SheetMaterial,),
    "tail.materials.pushrod": (RodMaterial, StripMaterial),
    "wing.materials.skin": (SheetMaterial,),
    "wing.materials.spar_web": (SheetMaterial,),
}

_STOCK_NAME = {SheetMaterial: "sheet", StripMaterial: "strip", RodMaterial: "rod"}


def _get(obj: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def _check_references(
    spec: ProjectSpec,
    materials: dict[str, Material],
    components: dict[str, Component],
    file: str,
) -> None:
    issues: list[Issue] = []
    for role, allowed in _MATERIAL_ROLES.items():
        ref = _get(spec, role)
        if ref is None:
            continue  # необов'язкова роль (залежить від типу крила / покупних деталей)
        mat = materials.get(ref)
        if mat is None:
            issues.append(Issue(file, role, f"матеріал '{ref}' не знайдено в materials"))
        elif not isinstance(mat, allowed):
            need = " або ".join(_STOCK_NAME[a] for a in allowed)
            issues.append(
                Issue(file, role, f"матеріал '{ref}' має stock {mat.stock}, потрібен {need}")
            )

    refs: list[tuple[str, str, ComponentKind]] = [
        (f"components.servos[{i}]", s, ComponentKind.servo)
        for i, s in enumerate(spec.components.servos)
    ]
    if spec.components.receiver:
        refs.append(("components.receiver", spec.components.receiver, ComponentKind.receiver))
    if spec.components.battery:
        refs.append(("components.battery", spec.components.battery, ComponentKind.battery))
    if spec.components.horn:
        refs.append(("components.horn", spec.components.horn, ComponentKind.horn))
    if spec.components.servo_tray:
        refs.append(("components.servo_tray", spec.components.servo_tray, ComponentKind.servo_tray))
    for path, ref, kind in refs:
        comp = components.get(ref)
        if comp is None:
            issues.append(Issue(file, path, f"компонент '{ref}' не знайдено в components"))
        elif comp.kind is not kind:
            issues.append(
                Issue(file, path, f"компонент '{ref}' має kind {comp.kind}, потрібен {kind}")
            )
    if issues:
        raise ConfigError(issues)


def _calibration_refs(
    calibration: CalibrationFile, materials: dict[str, Material], file: str
) -> list[Issue]:
    """Матеріали гребінок і тестів балки мають існувати в materials."""
    issues = []
    for key, items in (("comb", calibration.comb), ("beam_tests", calibration.beam_tests)):
        for i, item in enumerate(items):
            if item.material not in materials:
                issues.append(
                    Issue(file, f"{key}[{i}].material", f"матеріал '{item.material}' не знайдено")
                )
    return issues


def load_project(path: str | Path) -> Project:
    """Завантажити project.yaml і всі файли, на які він посилається."""
    path = Path(path)
    spec = _validate(ProjectSpec, _read_yaml(path), str(path))
    base = path.parent
    settings = load_settings(base / spec.files.settings if spec.files.settings else None)
    materials = load_materials(base / spec.files.materials)
    components = load_components(base / spec.files.components)
    _check_references(spec, materials, components, str(path))
    calibration = None
    if spec.files.calibration and (base / spec.files.calibration).is_file():
        cpath = base / spec.files.calibration
        calibration = _validate(CalibrationFile, _read_yaml(cpath), str(cpath))
        issues = _calibration_refs(calibration, materials, str(cpath))
        if issues:
            raise ConfigError(issues)
    return Project(spec, settings, materials, components, base, calibration)


def validate_data(data: dict[str, Any]) -> list[Issue]:
    """Перевірити вміст файлів проєкту з пам'яті (форма інтерфейсу), без запису на диск.

    ``data`` — {"project", "materials", "components", "settings", "calibration"} як після
    читання YAML; ``Issue.file`` — ключ файлу, ``Issue.path`` — шлях поля в ньому.
    Перевіряє все, що й ``load_project``: схеми, перехресні правила, посилання на матеріали
    й компоненти. Збирає помилки всіх файлів, а не лише першого."""
    issues: list[Issue] = []

    def check[M: BaseModel](model: type[M], value: Any, file: str) -> M | None:
        try:
            return _validate(model, value, file)
        except ConfigError as e:
            issues.extend(e.issues)
            return None

    spec = check(ProjectSpec, data.get("project") or {}, "project")
    user = data.get("settings") or {}
    if not isinstance(user, dict):
        issues.append(Issue("settings", "", "очікується об'єкт верхнього рівня"))
        user = {}
    check(Settings, _deep_merge(default_settings_data(), user), "settings")
    materials: dict[str, Material] | None = None
    components: dict[str, Component] | None = None
    parsed_m = check(MaterialsFile, data.get("materials") or {}, "materials")
    if parsed_m is not None:
        try:
            materials = _index_unique(parsed_m.materials, "materials", "materials")
        except ConfigError as e:
            issues.extend(e.issues)
    parsed_c = check(ComponentsFile, data.get("components") or {"components": []}, "components")
    if parsed_c is not None:
        try:
            components = _index_unique(parsed_c.components, "components", "components")
        except ConfigError as e:
            issues.extend(e.issues)
    if spec is not None and materials is not None and components is not None:
        try:
            _check_references(spec, materials, components, "project")
        except ConfigError as e:
            issues.extend(e.issues)
    if data.get("calibration"):
        cal = check(CalibrationFile, data["calibration"], "calibration")
        if cal is not None and materials is not None:
            issues.extend(_calibration_refs(cal, materials, "calibration"))
    return issues
