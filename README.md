# Avia

Проєктування авіамоделей, які літають: від параметрів і наявних матеріалів до розрахунку
стійкості та DXF для лазерного ЧПУ. Специфікація — [`docs/spec.md`](docs/spec.md),
терміни — [`GLOSSARY.md`](GLOSSARY.md), рішення — [`docs/adr/`](docs/adr/).

## Встановлення

```bash
brew install uv
uv sync
```

## Команди

```bash
uv run avia design examples/glider/project.yaml        # розрахунок, корекція, DXF по листах, bom.csv
uv run avia rib examples/glider/project.yaml --twist -2 --id W1-R01   # одна нервюра → DXF
uv run avia comb examples/glider/project.yaml          # калібрувальні гребінки
uv run avia polar examples/glider/project.yaml --re 100000 --airfoil sd7037
```

Результати `avia design` у `out/`:
- `sheets/<матеріал>-<лист><зона>.dxf` — по одному файлу на захід лазера. Лист, довший за поле
  лазера, ріжеться за кілька заходів: зона `a` — перші `bed.x` мм, потім лист зсувається, зона `b` — решта;
- `bom.csv` — листи, деталі (з номерами листів), рейки й розкрій заготовок, компоненти.

## Калібрування

Після першої вирізки, збирання й польотів впишіть виміри в `calibration.yaml` поруч із
`project.yaml` (шаблон — `examples/glider/calibration.example.yaml`): результат гребінки й шипа-
зразка, зважені деталі й вузли, масу та ЦТ готової моделі, ЦТ після підгонки польотами.
`avia design` порівняє виміри з прогнозом, уточнить kerf/посадку, густини, частку клею,
обтяжку й поправку NP і перерахує модель; файли проєкту не змінюються, усе видно у звіті.

## XFOIL

Поляри профілів рахує XFOIL 6.99 (ADR-0004). У Homebrew його немає, тому збираємо
з джерел без графіки:

```bash
brew install gcc
curl -LO https://web.mit.edu/drela/Public/web/xfoil/xfoil6.99.tgz
tar xzf xfoil6.99.tgz
scripts/xfoil/build.sh Xfoil
```

Бінарник ставиться в `~/.local/bin/xfoil`. Інший шлях можна вказати змінною
`AVIA_XFOIL`. Поляри кешуються в `~/.cache/avia/polars/` (або `AVIA_CACHE_DIR`).
Тести, що потребують справжнього XFOIL, мають маркер `xfoil` і пропускаються, якщо
його немає.

## AVL (лише для тестів)

AVL 3.40 — еталон для звірки нейтральної точки (ADR-0003); робоча програма його не використовує.

```bash
curl -LO https://web.mit.edu/drela/Public/web/avl/avl3.40b.tgz
tar xzf avl3.40b.tgz
scripts/avl/build.sh Avl
```

Тести з маркером `avl` пропускаються, якщо AVL немає.

## Тести

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
