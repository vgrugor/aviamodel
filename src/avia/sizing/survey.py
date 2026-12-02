"""Підбір профілю: перебір кандидатів із повним розрахунком моделі (airfoil-search/02).

Кандидати — профілі бібліотеки й сімейство NACA 4-digit (вигнутість 2/4/6 %, положення
30/40 %, товщина 10/12/14 %). Для кожного — той самий проєкт з одним профілем на все
крило (``root_airfoil`` = кандидат, без ``tip_airfoil``):

1. конструкція: нервюри мають вміщуватися на всіх станціях, а над прорізом під стінку лонжерона
   («у замок») лишатися не тоншими за мінімальну перемичку — інакше «непридатний» з
   причиною, без розрахунку;
2. повний ``run_sizing`` (як ``avia design``, без деталей і 3D) з коротшим таймаутом
   XFOIL — профіль, для якого XFOIL не сходиться, не тримає весь перебір.

Вільний політ: довжина носа підбирається один раз для поточного профілю й далі фіксується
(на зниження майже не впливає, а підбір множив би час у 6–8 разів).

Критерій — мінімальна швидкість зниження (розрахунковий режим ``run_sizing`` — саме мінімум
зниження). XFOIL при Re < 50 000 ненадійний: порівняння відносне.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from ..airfoil import AirfoilLibrary
from ..airfoil.xfoil import XfoilError
from ..config import Project
from ..config.models import ProjectSpec, WingConstruction
from .loop import run_sizing
from .nose import with_nose

NACA_FAMILY = [f"naca{m}{p}{t:02d}" for m in (2, 4, 6) for p in (3, 4) for t in (10, 12, 14)]
WARNING = (
    "XFOIL при Re < 50 000 ненадійний (ламінарний відрив): порівняння профілів відносне, "
    "остаточно покаже політ"
)


@dataclass(frozen=True)
class SurveyRow:
    airfoil: str
    source: str
    """«бібліотека» або «NACA»."""
    thickness: float
    """Відносна товщина, %."""
    camber: float
    """Вигнутість, %."""
    status: str
    """ok — пораховано; unfit — конструкція не вміщується; xfoil — XFOIL не зійшовся;
    error — інша помилка."""
    reason: str = ""
    current: bool = False
    sink: float | None = None
    """Швидкість зниження в розрахунковому режимі, м/с."""
    l_over_d: float | None = None
    v: float | None = None
    wing_incidence: float | None = None
    decalage: float | None = None
    mass: float | None = None
    ballast: float | None = None
    criteria_ok: bool | None = None
    failing: tuple[str, ...] = field(default_factory=tuple)
    bevel: float | None = None
    """Довжина скосу обшивки від ЗК (foam_wrap), мм."""
    re_root: float | None = None


def candidates(library: AirfoilLibrary, current: str) -> list[tuple[str, str]]:
    names = [(n, "бібліотека") for n in library.available()]
    names += [(n, "NACA") for n in NACA_FAMILY]
    seen: set[str] = set()
    out = []
    for n, src in [(current.lower(), "поточний"), *names]:
        if n not in seen:
            seen.add(n)
            out.append((n, src))
    return out


def with_airfoil(project: Project, name: str) -> Project:
    """Той самий проєкт з одним профілем на все крило."""
    data = project.spec.model_dump()
    data["wing"]["root_airfoil"] = name
    for p in data["wing"]["panels"]:
        p["tip_airfoil"] = None
    spec = ProjectSpec.model_validate(data)
    spec._control_notes = project.spec.control_notes
    return replace(project, spec=spec)


def construction_issue(project: Project, library: AirfoilLibrary) -> str | None:
    """Причина, чому конструкція не вміщується в профіль, або None."""
    from ..geometry import build_wing
    from ..parts2d import build_rib_parts

    wing = build_wing(project, library)
    ribs = build_rib_parts(project, wing)
    missing = [r.id for r in ribs if r.quantity == 0]
    if not missing and project.spec.wing.construction is WingConstruction.foam_wrap:
        # «у замок»: над прорізом знизу до середини лишається половина висоти нервюри на
        # лінії лонжерона — тонша за мінімальну перемичку нервюра зламається при збиранні
        from ..parts2d.foam_ribs import foam_rib_body, web_slot_bounds

        min_web = project.settings.parts.min_web
        made = {r.id for r in ribs if r.quantity > 0}
        weakest = None
        for st in wing.stations:
            if st.id not in made:
                continue
            body, u = foam_rib_body(project, wing, st)
            _, mid, hi = web_slot_bounds(body, u)
            if weakest is None or hi - mid < weakest[0]:
                weakest = (hi - mid, st.id)
        if weakest is not None and weakest[0] < min_web - 0.05:
            return (
                f"нервюра слабка над прорізом лонжерона: {weakest[0]:.1f} мм < {min_web:g} мм "
                f"({weakest[1]}) — профіль затонкий для «замка»"
            )
    if missing:
        return (
            f"нервюра не вміщується ({', '.join(missing)}) — профіль затонкий для обшивки "
            f"{project.materials[project.spec.wing.materials.skin].thickness.measured:g} мм"
            if project.spec.wing.construction is WingConstruction.foam_wrap
            else f"нервюра не вміщується ({', '.join(missing)})"
        )
    return None


def prepare(project: Project, library: AirfoilLibrary, timeout: float) -> Project:
    """Базовий проєкт перебору: короткий таймаут XFOIL; для вільного польоту — ніс підібрано
    один раз і зафіксовано."""
    s = project.settings
    s = s.model_copy(update={"aero": s.aero.model_copy(update={"xfoil_timeout": timeout})})
    project = replace(project, settings=s)
    if project.spec.free_flight and s.free_flight.fit_nose:
        result = run_sizing(project, library)
        if result.nose is not None:
            project = with_nose(project, result.nose.length)
        s = project.settings
        project = replace(
            project,
            settings=s.model_copy(
                update={"free_flight": s.free_flight.model_copy(update={"fit_nose": False})}
            ),
        )
    return project


def evaluate(project: Project, library: AirfoilLibrary, name: str, source: str) -> SurveyRow:
    from ..parts2d.wrap_skin import bevel_lengths

    current = name == project.spec.wing.root_airfoil.lower()
    try:
        af = library.get(name)
    except (KeyError, ValueError) as e:
        return SurveyRow(name, source, 0, 0, "error", f"профіль не знайдено: {e}", current)
    t = float(af.max_thickness()[0] * 100)
    camber = float(np.max((af.upper + af.lower) / 2) * 100)
    base = SurveyRow(name, source, t, camber, "ok", "", current)
    p = with_airfoil(project, name)
    issue = construction_issue(p, library)
    if issue:
        return replace(base, status="unfit", reason=issue)
    try:
        result = run_sizing(p, library)
    except XfoilError as e:
        return replace(base, status="xfoil", reason=f"XFOIL не зійшовся: {e}")
    except Exception as e:  # noqa: BLE001 — один профіль не має зупиняти весь перебір
        if "не перетинає CL = 0" in str(e):
            # сильно вигнутий профіль: на малому Re XFOIL не сходиться на від'ємних кутах
            return replace(
                base,
                status="xfoil",
                reason="XFOIL не дав поляру до CL = 0 (сильно вигнутий профіль на малому Re)",
            )
        return replace(base, status="error", reason=str(e))
    st = result.state
    a = st.aero
    bevel = None
    if p.spec.wing.construction is WingConstruction.foam_wrap:
        bevel = float(max(bevel_lengths(p, st.assembly.wing.stations[0])))
    return replace(
        base,
        sink=float(a.sink_design),
        l_over_d=float(a.l_over_d),
        v=float(a.v_design),
        wing_incidence=float(st.assembly.wing_incidence_deg),
        decalage=float(a.decalage_deg),
        mass=float(st.balance.mass),
        ballast=float(st.balance.ballast),
        criteria_ok=bool(result.ok),
        failing=tuple(c.title for c in result.criteria if not c.ok)
        + (() if st.converged else ("ітерації не зійшлися",)),
        bevel=bevel,
        re_root=float(a.re_root_design),
    )


def survey(
    project: Project,
    library: AirfoilLibrary | None = None,
    names: list[str] | None = None,
    timeout: float = 30.0,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[SurveyRow]:
    """Перебрати кандидатів; результат — придатні за зниженням, далі з проблемами й
    непридатні."""
    library = library or AirfoilLibrary.for_project(project)
    current = project.spec.wing.root_airfoil
    cands = candidates(library, current)
    if names:
        wanted = {n.lower() for n in names} | {current.lower()}
        cands = [c for c in cands if c[0] in wanted] + [
            (n, "задано") for n in sorted(wanted - {c[0] for c in cands})
        ]
    base = prepare(project, library, timeout)
    rows = []
    for i, (name, source) in enumerate(cands, start=1):
        if progress:
            progress(i, len(cands), name)
        rows.append(evaluate(base, library, name, source))
    # спершу ті, що проходять усі критерії (за зниженням), далі пораховані з проблемами
    # (не зійшлося, критерії) — їхнім числам довіряти менше, далі непридатні
    done = [r for r in rows if r.status == "ok"]
    good = sorted((r for r in done if r.criteria_ok), key=lambda r: r.sink or 1e9)
    weak = sorted((r for r in done if not r.criteria_ok), key=lambda r: r.sink or 1e9)
    rest = [r for r in rows if r.status != "ok"]
    return good + weak + rest


def to_json(rows: list[SurveyRow], project: Project) -> dict:
    return {
        "current": project.spec.wing.root_airfoil,
        "warning": WARNING,
        "rows": [asdict(r) for r in rows],
    }
