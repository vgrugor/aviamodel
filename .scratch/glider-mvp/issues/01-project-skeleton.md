# 01. Каркас проєкту, завантаження YAML, CLI

Status: resolved
Type: task

## Що зробити
Пакет `avia` (uv, pytest, ruff). Моделі та валідація для `project.yaml`, `settings.yaml`, `materials.yaml` і `components.yaml` з людськими повідомленнями про помилки. Команда `avia design project.yaml` створює `out/`. Приклад проєкту для планера 1.5 м, дефолтні settings (усі пороги зі спеки §7), приклад матеріалів (бальза 1.5/2/3 мм, фанера 1.5/3 мм) з виміряною товщиною, kerf і clearance.

## Критерії приймання
- [x] Невалідний YAML дає зрозумілу помилку з шляхом до поля
- [x] `avia design examples/glider.yaml` відпрацьовує без помилок і створює `out/`
- [x] Одиниці й осі зафіксовані в docstring моделі (спека §3)

Див. [`docs/spec.md`](../../../docs/spec.md), [`GLOSSARY.md`](../../../GLOSSARY.md).
## Comments

**2026-11-28 — виконано.** Пакет `src/avia` (uv, Python 3.12, pydantic + pyyaml), схеми в `avia/config/models.py`, завантаження й крос-перевірки посилань у `avia/config/loader.py`, вбудовані налаштування `avia/defaults/settings.yaml` (часткове злиття з `settings.yaml` проєкту), CLI `avia design`. Приклад: `examples/glider/`. Тести: `tests/test_config.py` (18 штук). MVP-обмеження схеми (лише glider/high/conventional) перевіряє валідатор `ProjectSpec._mvp_scope`.
