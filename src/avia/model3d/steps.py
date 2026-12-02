"""Порядок збирання за типами деталей; перевизначення — ``assembly`` у project.yaml."""

from __future__ import annotations

from fnmatch import fnmatch

from ..config.models import WingConstruction
from .bodies import Body

STEPS: list[tuple[int, str, tuple[str, ...]]] = [
    (1, "Нервюри на стапелі (ніжками на стапельну дошку)", ("W-R*",)),
    (2, "Нижні полиці лонжерона в пази нервюр", ("W*-spar_cap_bottom*",)),
    (3, "Передня й задня кромки", ("W*-leading_edge*", "W*-trailing_edge*")),
    (4, "Верхні полиці лонжерона", ("W*-spar_cap_top*",)),
    (5, "Верхня обшивка D-box; після зняття зі стапеля — нижня", ("W*-SKT*", "W*-SKB*")),
    (
        6,
        "Шпангоути в пази дублерів і бортів; накладки під палички для гумок — на дублери",
        ("F-0*", "F-1*", "F-DBL*", "F-DWL*", "F-SIDE*"),
    ),
    (7, "Днище, рамка серво", ("F-BOTTOM*", "F-SERVO*")),
    (8, "Палуба й люк", ("F-DECK*", "F-HATCH*")),
    (9, "Стабілізатор і кіль", ("T-STAB*", "T-FIN*")),
    (10, "Рулі на CA-петлях, кабанчики", ("T-ELEV*", "T-RUDDER*", "T-HORN*")),
    (11, "Тяги", ("P-*",)),
]

# крило foam_wrap (ADR-0008): каркас «у замок» без стапеля, потім обгортальна обшивка;
# фюзеляж і оперення — як у наборної моделі
FOAM_STEPS: list[tuple[int, str, tuple[str, ...]]] = [
    (
        1,
        "Модулі панелей, кожна половина окремо: стінку лонжерона — виступами в пази низу "
        "обшивки, нервюри згори — у прорізи стінки й пази обшивки (торцеві — у вирізи краю)",
        ("W-R*", "W*-WEB*"),
    ),
    (
        2,
        "Обгортальна обшивка: каркас стоїть на низу; згин по носку, верх на виступи; "
        "біля ЗК низ і верх сточити на клин і склеїти між собою — на кожен модуль окремо",
        ("W*-SKIN*",),
    ),
    (
        3,
        "Склеїти модулі: ключ стику вклеїти в кишені обох модулів одночасно → торці обшивки й "
        "торцеві нервюри → контроль висоти кінця крила → скотч через стик",
        ("W-KEY*",),
    ),
    (
        4,
        "Фіксатор крила W-LOC: покласти зібране крило на ложемент, підсунути пластину знизу "
        "між шпангоутами й приклеїти до нижньої поверхні крила по кореневому стику",
        ("W-LOC",),
    ),
    *((n - 1, t, pats) for n, t, pats in STEPS if n >= 6),
]


CONTROL_PATTERNS = ("T-ELEV*", "T-RUDDER*", "T-HORN*", "F-SERVO*", "P-*")
"""Деталі керування — у вільнолітаючої моделі їх немає."""
FREE_TITLES = {"Днище, рамка серво": "Днище"}


def _table(
    construction: WingConstruction, free_flight: bool = False
) -> list[tuple[int, str, tuple[str, ...]]]:
    table = FOAM_STEPS if construction is WingConstruction.foam_wrap else STEPS
    if not free_flight:
        return table
    # без кроків рулів і тяг; нумерація суцільна
    out = []
    for _, title, pats in table:
        kept = tuple(p for p in pats if p not in CONTROL_PATTERNS)
        if kept:
            out.append((len(out) + 1, FREE_TITLES.get(title, title), kept))
    return out


def step_titles(
    overrides: dict[int, str] | None = None,
    construction: WingConstruction = WingConstruction.built_up,
    free_flight: bool = False,
) -> dict[int, str]:
    titles = {n: t for n, t, _ in _table(construction, free_flight)}
    titles.update(overrides or {})
    return titles


def assign_steps(
    bodies: list[Body],
    overrides: list[tuple[str, int]] | None = None,
    construction: WingConstruction = WingConstruction.built_up,
    free_flight: bool = False,
) -> dict[str, int]:
    """Крок збирання для кожного тіла: перевизначення з project.yaml мають пріоритет."""
    table = _table(construction, free_flight)
    out = {}
    for b in bodies:
        step = None
        for pattern, n in overrides or []:
            if fnmatch(b.id, pattern) or fnmatch(b.part, pattern):
                step = n
                break
        if step is None:
            step = next(
                (
                    n
                    for n, _, pats in table
                    if any(fnmatch(b.id, p) or fnmatch(b.part, p) for p in pats)
                ),
                max(n for n, _, _ in table) + 1,
            )
        out[b.id] = step
    return out
