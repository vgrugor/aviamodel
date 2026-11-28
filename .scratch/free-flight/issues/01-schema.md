# 01. Схема: layout.control, необов'язкові компоненти керування

Status: resolved
Type: task

## Що зробити
`layout.control: rc | none` (за замовчуванням `rc`). При `none` компоненти керування (`servos`, `receiver`, `battery`, `horn`, `servo_tray`) і матеріали `tail.materials.horn` / `servo_mount` / `pushrod` необов'язкові; вказані — попередження, що ігноруються. Для `rc` валідація як зараз (зокрема `_made_or_bought`).

## Критерії приймання
- [x] Приклади glider і foam800 працюють без змін
- [x] Проєкт `control: none` без компонентів керування завантажується
- [x] `control: rc` без серво — зрозуміла помилка, як зараз

Див. [`spec.md`](../spec.md).

## Comments

**2026-11-28 — виконано.** `layout.control: rc | none` (`ControlMode`, за замовчуванням `rc`); `spec.free_flight`. Для `rc` валідатор `_control` вимагає `components.servos` (≥ 1), `receiver`, `battery`, `tail.materials.pushrod` — одна помилка з переліком відсутніх і підказкою про `control: none`; пари кабанчик/рамка — як раніше. Для `none` вказані елементи керування прибираються зі spec (решта програми їх не бачить), а `spec.control_notes` дає попередження «ігнорується: …» — воно йде в `Assembly.notes` і в консоль/звіт. `components:` у project.yaml тепер можна не писати. Тести: `tests/test_free_flight_schema.py`.

Поки `avia design` для `control: none` відмовляє зрозумілою помилкою (замість падіння в оперенні) — заглушку в `cli._design` прибрати в задачах 02–03.
