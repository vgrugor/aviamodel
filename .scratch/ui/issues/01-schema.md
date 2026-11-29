# 01. JSON Schema і підказки в редакторі

Status: resolved
Type: task

## Що зробити
`avia schema [--out теки]` — JSON Schema для `project.yaml`, `materials.yaml`, `components.yaml`, `settings.yaml`, `calibration.yaml` з моделей pydantic: описи полів (з докстрінгів), одиниці, допустимі значення, значення за замовчуванням для налаштувань. У прикладах (`examples/foam800`, `examples/free800`) і в шаблонах — рядок `# yaml-language-server: $schema=…`. Коротка інструкція в README (VS Code + розширення YAML).

## Критерії приймання
- [x] Схеми валідні (JSON Schema draft 2020-12) і приймають усі приклади
- [x] Описи полів українською з'являються в схемі
- [x] Неправильне поле в прикладі — помилка за схемою (тест)

Див. [`spec.md`](../spec.md).

## Comments

**2026-11-29 — виконано.**
- `config/schema.py`: схеми з моделей pydantic для project/materials/components/settings/calibration; описи — з докстрінгів полів (`use_attribute_docstrings` у базовій моделі `Strict`), для налаштувань ще й з коментарів у `defaults/settings.yaml`. Схема `settings.yaml` часткова: жодних `required`, вбудовані значення — `default`. Автоматичні англійські заголовки pydantic прибрано (редактор показував би їх замість опису). Перехресні перевірки — лише в програмі.
- `avia schema [--out теки]` — записати схеми (за замовчуванням `schemas/`); `avia schema --project <тека>` — у `<тека>/.avia/schema/` і першим рядком кожного YAML проєкту `# yaml-language-server: $schema=…` (повторний запуск не дублює).
- Репозиторій: `schemas/` (згенеровані; тест перевіряє, що актуальні), `examples/foam800`, `free800` — з підказкою на `../../schemas/`. README: розділ «Підказки в редакторі YAML».
- Тести: `tests/test_schema.py` (draft 2020-12, приклади проходять, описка — помилка, українські описи й стандартні значення, актуальність `schemas/`, команда для проєкту). `jsonschema` — dev-залежність.
- `~/models/glider2000` — підказки додано.
