"""Порядок збирання за типами деталей; перевизначення — ``assembly`` у project.yaml."""

from __future__ import annotations

from fnmatch import fnmatch

from .bodies import Body

STEPS: list[tuple[int, str, tuple[str, ...]]] = [
    (1, "Нервюри на стапелі (ніжками на стапельну дошку)", ("W-R*",)),
    (2, "Нижні полиці лонжерона в пази нервюр", ("W*-spar_cap_bottom*",)),
    (3, "Передня й задня кромки", ("W*-leading_edge*", "W*-trailing_edge*")),
    (4, "Верхні полиці лонжерона", ("W*-spar_cap_top*",)),
    (5, "Верхня обшивка D-box; після зняття зі стапеля — нижня", ("W*-SKT*", "W*-SKB*")),
    (6, "Шпангоути в пази дублерів і бортів", ("F-0*", "F-1*", "F-DBL*", "F-SIDE*")),
    (7, "Днище, рамка серво", ("F-BOTTOM*", "F-SERVO*")),
    (8, "Палуба й люк", ("F-DECK*", "F-HATCH*")),
    (9, "Стабілізатор і кіль", ("T-STAB*", "T-FIN*")),
    (10, "Рулі на CA-петлях, кабанчики", ("T-ELEV*", "T-RUDDER*", "T-HORN*")),
    (11, "Тяги", ("P-*",)),
]


def step_titles(overrides: dict[int, str] | None = None) -> dict[int, str]:
    titles = {n: t for n, t, _ in STEPS}
    titles.update(overrides or {})
    return titles


def assign_steps(
    bodies: list[Body], overrides: list[tuple[str, int]] | None = None
) -> dict[str, int]:
    """Крок збирання для кожного тіла: перевизначення з project.yaml мають пріоритет."""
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
                    for n, _, pats in STEPS
                    if any(fnmatch(b.id, p) or fnmatch(b.part, p) for p in pats)
                ),
                max(n for n, _, _ in STEPS) + 1,
            )
        out[b.id] = step
    return out
