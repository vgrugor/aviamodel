# 01. Схема: тип крила, обмеження, скотч, покупні кабанчики, безпека міцності

Status: resolved
Type: task

## Що зробити
`wing.construction: built_up | foam_wrap`. Для foam_wrap: ≤ 2 панелі, закрутка 0 (помилка з поясненням), матеріали крила — `skin`, `rib`, `heavy_rib`, `spar_web` (рейки ПК/ЗК і полиць не потрібні). Налаштування `foam.*` (te_glue_width 12, spar_position 0.29, spar_joint_offset, rib_min_height), `tape.*` (45 мм, 0.04 мм, 0.40 г/дм², 40 Н/см, перехлест 5). Компоненти нових видів `horn` (маса, отвори) і `servo_tray`; `tail.horns`/`fuselage.servo_tray` можуть посилатися на покупні компоненти замість матеріалу. Міцність піни в `structure.*_strength.foam`. Безпека: перевірка лонжерона без міцності матеріалу — непройдена.

## Критерії приймання
- [x] Наборне крило (приклад 1.5 м) працює без змін
- [x] foam_wrap із закруткою чи 3 панелями дає зрозумілу помилку
- [x] Лонжерон з матеріалу без міцності → ❌, не ✅

Див. [`spec.md`](../spec.md), [ADR-0008](../../../docs/adr/0008-foam-wrap-wing.md).

## Comments

**2026-11-28 — виконано.** `wing.construction` (`built_up` за замовчуванням | `foam_wrap`); обов'язкові матеріали крила за типом (`WING_ROLES`): built_up — як раніше, foam_wrap — `rib`, `heavy_rib`, `skin`, `spar_web`. Для foam_wrap валідація: ≤ 2 панелі, закрутка 0. Компоненти `horn` (з обов'язковими `holes`) і `servo_tray`; `tail.materials.horn` / `servo_mount` або `components.horn` / `servo_tray` — рівно одне з пари. Налаштування `foam.*`, `tape.*`, міцність `foam` (0.25 / 0.20 МПа). Безпека: лонжерон з матеріалу без міцності тепер ❌ (раніше мовчки ✅). Тести: `tests/test_foam_schema.py`, оновлено `test_spar.py`.

Поки що геометрія й деталі foam_wrap не реалізовані (задачі 02–09): проєкт foam_wrap завантажується, але `avia design` для нього ще не працює.
