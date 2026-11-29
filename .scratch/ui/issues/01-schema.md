# 01. JSON Schema і підказки в редакторі

Status: ready-for-agent
Type: task

## Що зробити
`avia schema [--out теки]` — JSON Schema для `project.yaml`, `materials.yaml`, `components.yaml`, `settings.yaml`, `calibration.yaml` з моделей pydantic: описи полів (з докстрінгів), одиниці, допустимі значення, значення за замовчуванням для налаштувань. У прикладах (`examples/foam800`, `examples/free800`) і в шаблонах — рядок `# yaml-language-server: $schema=…`. Коротка інструкція в README (VS Code + розширення YAML).

## Критерії приймання
- [ ] Схеми валідні (JSON Schema draft 2020-12) і приймають усі приклади
- [ ] Описи полів українською з'являються в схемі
- [ ] Неправильне поле в прикладі — помилка за схемою (тест)

Див. [`spec.md`](../spec.md).
