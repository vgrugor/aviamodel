"""Підбір довжини носа вільнолітаючої моделі (``layout.control: none``).

Без серво, приймача й акумулятора ЦТ зміщується назад, і модель треба довантажити в
носі. Довший ніс дає довше плече баласту, тож баласту треба менше; але задовгий ніс
сам перевантажує модель на ніс (рухомих компонентів, щоб це виправити, немає).
Тому шукаємо довжину, за якої баласту лишається рівно ``free_flight.trim_ballast`` —
запас для балансування в полі в обидва боки.

Баласт монотонно спадає з довжиною носа, тож довжина знаходиться бісекцією. Вузли
``fuselage.side`` і ``plan`` з x < 0 масштабуються пропорційно (форма носа зберігається).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..airfoil import AirfoilLibrary
from ..config import Project
from ..config.models import ProjectSpec

TOLERANCE = 2.0
"""Точність довжини носа, мм."""


@dataclass(frozen=True)
class NoseFit:
    original: float
    length: float
    ballast: float
    """Баласт при підібраній довжині, г."""
    note: str = ""


def nose_length(spec: ProjectSpec) -> float:
    return -spec.fuselage.side[0].x


def with_nose(project: Project, length: float) -> Project:
    """Проєкт із носом довжини ``length``: вузли з x < 0 масштабуються."""
    spec = project.spec
    k = length / nose_length(spec)
    data = spec.model_dump()
    for key in ("side", "plan"):
        for p in data["fuselage"][key]:
            if p["x"] < 0:
                p["x"] *= k
    new = ProjectSpec.model_validate(data)
    new._control_notes = spec.control_notes  # приватне поле не переживає model_dump
    return replace(project, spec=new)


def fit_nose(project: Project, ballast_at) -> tuple[Project, NoseFit]:  # noqa: ANN001
    """``ballast_at(project) -> г`` — баласт після збіжності для заданого проєкту."""
    ff = project.settings.free_flight
    l0 = nose_length(project.spec)
    lo = max(ff.nose_length.min or 0.0, project.settings.fuselage.ballast_bay_length + 20.0)
    hi = ff.nose_length.max or ff.max_nose_to_tail * project.spec.tail.stabilizer.x_le
    hi = max(hi, lo)
    trim = ff.trim_ballast

    b_hi = ballast_at(with_nose(project, hi))
    if b_hi > trim:
        note = (
            f"ніс упирається в межу {hi:.0f} мм (free_flight.nose_length.max або "
            f"max_nose_to_tail): баласт {b_hi:.0f} г замість запасу {trim:g} г — щоб менше, "
            "полегште хвіст або збільште межу"
        )
        return with_nose(project, hi), NoseFit(l0, hi, b_hi, note)
    b_lo = ballast_at(with_nose(project, lo))
    if b_lo <= trim:
        note = (
            f"найкоротший ніс {lo:.0f} мм (межа free_flight.nose_length.min) уже дає "
            f"баласт {b_lo:.0f} г — модель може бути перевантажена на ніс"
        )
        return with_nose(project, lo), NoseFit(l0, lo, b_lo, note)
    # b(lo) > trim ≥ b(hi): шукаємо найдовший ніс, де баласт ще ≥ запасу
    b_best = b_lo
    while hi - lo > TOLERANCE:
        mid = 0.5 * (lo + hi)
        b = ballast_at(with_nose(project, mid))
        if b > trim:
            lo, b_best = mid, b
        else:
            hi = mid
    length = round(lo)
    return with_nose(project, length), NoseFit(l0, length, b_best)


def make_ballast_probe(library: AirfoilLibrary, sections, converge):  # noqa: ANN001, ANN201
    """Баласт після збіжності — функція для ``fit_nose`` (лог ітерацій не зберігається)."""

    def probe(p: Project) -> float:
        return converge(p, library, sections, -1, []).balance.ballast

    return probe
