"""Групи складання для розкладки (grouped-nesting/01).

Кожна копія деталі належить одній групі; розкладка робиться окремо для кожної пари
«група + матеріал» (задача 02).

- Крило foam_wrap — по групі на кожну частину обшивки: ``W<n>-R`` і ``W<n>-L``. Нервюри —
  за панеллю, по одній копії в праву й ліву групу; коренева подвійна — по одній у W1-R і
  W1-L; подвійна нервюра зламу — внутрішня в групу внутрішньої панелі, зовнішня — зовнішньої;
  стінка лонжерона ріжеться по модулях панелей (modular-wing/01) — у групу свого модуля;
  ключ кореня — у W1-R (обидва шари), ключ зламу — у групу внутрішньої панелі кожної половини.
- Наборне крило — одна група ``W`` (обшивка D-box у нього ріжеться інакше).
- Оперення ``T-*`` → ``T``; фюзеляж ``F-*`` → ``F``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from ..config.models import WingConstruction
from ..geometry import StationKind
from ..parts2d import Part2D

TAIL, FUSELAGE, WING = "T", "F", "W"


def wing_group(panel: int, side: str) -> str:
    """Назва групи частини обшивки: панель з 0, сторона R/L."""
    return f"W{panel + 1}-{side}"


def assign_groups(asm) -> dict[str, list[Part2D]]:  # noqa: ANN001 — sizing.Assembly
    """Група → копії деталей (``quantity`` — скільки копій у цій групі)."""
    out: dict[str, list[Part2D]] = defaultdict(list)

    def put(group: str, part: Part2D, n: int) -> None:
        if n > 0:
            out[group].append(replace(part, quantity=n))

    foam = asm.wing.construction is WingConstruction.foam_wrap
    stations = {s.id: s for s in asm.wing.stations}

    for part in asm.ribs:
        st = stations.get(part.id[:5])  # торцеві нервюри розрізані ключем: W-R03N/W-R03T
        if not foam or st is None:
            put(WING, part, part.quantity)
            continue
        if st.kind is StationKind.brk:
            # дві нервюри зламу на кожну половину: внутрішня й зовнішня панелі
            per_side = part.quantity // 2
            inner, outer = st.panel - 1, st.panel
            for side in ("R", "L"):
                put(wing_group(inner, side), part, per_side // 2)
                put(wing_group(outer, side), part, per_side - per_side // 2)
        else:
            half = part.quantity // 2
            put(wing_group(st.panel, "R"), part, part.quantity - half)
            put(wing_group(st.panel, "L"), part, half)

    for part in asm.sheeting:
        if not foam:
            put(WING, part, part.quantity)
        elif "-SKIN-" in part.id:
            n = int(part.id[1 : part.id.index("-")]) - 1
            put(wing_group(n, part.id.rsplit("-", 1)[1]), part, part.quantity)
        elif part.id == "W-KEY0":
            put(wing_group(0, "R"), part, part.quantity)  # кореневий — обидва шари в W1-R
        elif part.id.startswith("W-KEY"):
            # ключ зламу перед панеллю n — у групу внутрішньої панелі своєї половини
            n = int(part.id[5:]) - 1
            put(wing_group(n - 1, "R"), part, part.quantity - part.quantity // 2)
            put(wing_group(n - 1, "L"), part, part.quantity // 2)
        elif "-WEB-" in part.id:
            # стінка модуля панелі: W<n>-WEB-<R|L>[k]
            n = int(part.id[1 : part.id.index("-")]) - 1
            put(wing_group(n, part.id.split("-WEB-")[1][0]), part, part.quantity)
        else:
            put(WING, part, part.quantity)

    for part in asm.tail_parts:
        put(TAIL if part.id.startswith("T-") else FUSELAGE, part, part.quantity)
    for part in asm.fuselage_parts:
        # фіксатор крила клеїться під корінь крила — у групу W1-R (wing-locator)
        put(wing_group(0, "R") if part.id == "W-LOC" else FUSELAGE, part, part.quantity)
    return dict(out)


def group_order(name: str) -> tuple:
    """Порядок груп: крило (за панеллю, R перед L), оперення, фюзеляж, решта."""
    if name.startswith("W") and "-" in name:
        n, side = name[1:].split("-", 1)
        return (0, int(n), side != "R")
    return ({WING: 0, TAIL: 1, FUSELAGE: 2}.get(name, 3), 0, False)


def group_title(name: str) -> str:
    """Людська назва групи: «Крило, панель 1, права половина», «Оперення», «Фюзеляж»."""
    if name.startswith("W") and "-" in name:
        n, side = name[1:].split("-", 1)
        half = "права" if side == "R" else "ліва"
        return f"Крило, панель {n}, {half} половина"
    return {WING: "Крило", TAIL: "Оперення", FUSELAGE: "Фюзеляж"}.get(name, name or "Усі деталі")
