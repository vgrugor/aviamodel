"""Ітерація розмірів, критерії «полетить» і автокорекція (спека §6–7).

Внутрішній цикл (збіжність): маса → швидкість і Re → поляри → NP → цільовий ЦТ →
балансування (компоненти, баласт) → нова маса й кути установки → … поки маса,
швидкість і кути не перестануть змінюватися.

Зовнішній цикл (автокорекція): якщо критерій не виконано і його можна виправити
дозволеним параметром (площа стабілізатора, площа кіля, хорди крила), параметр
змінюється в межах ``settings.sizing.*_scale`` і все рахується заново. Розмах, схема
й матеріали не змінюються. Якщо виправити нічим — зупинка з поясненням і порадою.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from ..aero import AeroResult, AnalyticalAero, LiftingLine, conditions_from
from ..airfoil import AirfoilLibrary
from ..config import Project
from ..config.models import ProjectSpec, Range
from ..mass import BalanceResult, balance, total
from ..structure import SparCheck, check_spar, propose_caps
from .assembly import Assembly, SectionCache, aircraft_aero, assemble, fuselage_np_shift, lift_shape
from .nose import NoseFit, fit_nose, make_ballast_probe

G = 9.80665


@dataclass(frozen=True)
class Criterion:
    key: str
    title: str
    value: float
    range: Range
    unit: str = ""

    @property
    def ok(self) -> bool:
        lo, hi = self.range.min, self.range.max
        return (lo is None or self.value >= lo - 1e-9) and (hi is None or self.value <= hi + 1e-9)

    def describe_range(self) -> str:
        lo, hi = self.range.min, self.range.max
        if lo is not None and hi is not None:
            return f"{lo:g}…{hi:g}"
        return f"≥ {lo:g}" if lo is not None else f"≤ {hi:g}"


@dataclass(frozen=True)
class Change:
    parameter: str
    before: float
    after: float
    reason: str


@dataclass(frozen=True)
class Iteration:
    round: int
    step: int
    mass: float
    v: float
    x_np: float
    x_cg: float
    ballast: float
    wing_incidence: float
    stab_incidence: float


@dataclass(frozen=True, eq=False)
class SizingState:
    assembly: Assembly
    aero: AeroResult
    balance: BalanceResult
    spar: SparCheck
    x_np: float
    """NP з поправками (bias моделі, фюзеляж)."""
    static_margin: float
    converged: bool


@dataclass(frozen=True, eq=False)
class SizingResult:
    project: Project
    state: SizingState
    criteria: tuple[Criterion, ...]
    changes: tuple[Change, ...]
    iterations: tuple[Iteration, ...]
    suggestions: tuple[str, ...]
    warnings: tuple[str, ...] = field(default=())
    nose: NoseFit | None = None
    """Вільний політ: підібрана довжина носа."""

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.criteria) and self.state.converged


# ------------------------------------------------------------ збіжність

ANGLE_TOL_DEG = 0.5
"""Збіжність кутів установки між ітераціями: точніше ложемент з XPS/бальзи не виставити."""


def converge(
    project: Project,
    library: AirfoilLibrary,
    sections: SectionCache,
    round_no: int,
    log: list[Iteration],
) -> SizingState:
    s = project.settings
    cond = conditions_from(s)
    aero = AnalyticalAero()
    sm_range = s.criteria.static_margin
    sm_target = 0.5 * ((sm_range.min or 0.05) + (sm_range.max or (sm_range.min or 0.05) + 0.1))

    i_w = i_t = 0.0
    asm = assemble(project, library, i_w, i_t)
    items = asm.mass_items()
    mass, _ = total(items)
    s_area = 2 * sum(0.5 * (p.chord0 + p.chord1) * (p.y1 - p.y0) for p in asm.wing.panels) * 1e-6
    v = math.sqrt(2 * mass * 1e-3 * G / (cond.air_density * s_area * 0.7))

    converged = False
    state = None
    # швидкість для вибору поляр (Re) — неповним кроком: на малих Re якість різко зростає з
    # Re (вища швидкість → краща поляра → повільніший режим), і повний крок перескакує
    # розв'язок. Щойно різниця змінює знак — крок удвічі менший (як бісекція): інакше на
    # крутій ділянці поляр ітерації ходили по колу між двома режимами
    v_polar = v
    relax, last_sign = 0.5, 0.0
    for step in range(s.sizing.max_iterations):
        if step:
            asm = assemble(project, library, i_w, i_t)
            items = asm.mass_items()
        # NP від ЦТ не залежить — перший прохід з будь-яким ЦТ
        probe = aero.analyze(aircraft_aero(asm, sections, v_polar, 0.0, mass), cond)
        mac = probe.wing.mac
        x_np = (
            probe.x_np
            - s.aero.np_bias * mac
            + fuselage_np_shift(asm, probe.wing.area, probe.cl_alpha_wing)
        )
        target = x_np - sm_target * mac
        bal = balance(items, asm.fuselage, target)
        r = aero.analyze(aircraft_aero(asm, sections, v_polar, float(bal.cg[0]), bal.mass), cond)
        sm = (x_np - float(bal.cg[0])) / mac
        log.append(
            Iteration(
                round_no,
                step,
                bal.mass,
                r.v_design,
                x_np,
                float(bal.cg[0]),
                bal.ballast,
                r.alpha_design_deg,
                r.htail_incidence_deg,
            )
        )

        # крок звузився до 1/32 — швидкість для поляр затиснута біля стрибка режиму (два
        # близькі мінімуми зниження міняються місцями): точнішої узгодженості немає
        polar_stale = abs(r.v_design - v_polar) / v_polar > 0.01 and relax > 1 / 32
        done = (
            abs(bal.mass - mass) < s.sizing.mass_tolerance
            and abs(r.v_design - v) / v < 0.01
            and abs(r.alpha_design_deg - i_w) < ANGLE_TOL_DEG
            and abs(r.htail_incidence_deg - i_t) < ANGLE_TOL_DEG
            and not polar_stale
        )
        mass, v = bal.mass, r.v_design
        if polar_stale:
            sign = math.copysign(1.0, v - v_polar)
            if last_sign and sign != last_sign:
                relax *= 0.5
            last_sign = sign
            v_polar += relax * (v - v_polar)
        i_w, i_t = r.alpha_design_deg, r.htail_incidence_deg
        ll = LiftingLine(aircraft_aero(asm, sections, v_polar, float(bal.cg[0]), mass).wing)
        spar = check_spar(
            project, asm.wing, mass, shape=lift_shape(ll, math.radians(r.alpha_design_deg))
        )
        state = SizingState(asm, r, bal, spar, x_np, sm, done)
        if done:
            converged = True
            break
    assert state is not None
    if not converged:
        state = replace(state, converged=False)
    # фінальна збірка з остаточними кутами (деталі ложемента й площадки) — тими, що у звіті
    asm = assemble(project, library, state.aero.alpha_design_deg, state.aero.htail_incidence_deg)
    return replace(state, assembly=asm, converged=converged)


# ------------------------------------------------------------ критерії


def evaluate(project: Project, st: SizingState) -> list[Criterion]:
    c = project.settings.criteria
    r = st.aero
    ballast_fraction = st.balance.ballast / st.balance.mass if st.balance.mass else 0.0
    spar_ok = 1.0 if st.spar.ok else 0.0
    return [
        Criterion("static_margin", "Статичний запас", st.static_margin, c.static_margin, "САХ"),
        Criterion("vh", "Об'єм стабілізатора Vh", r.vh, c.vh),
        Criterion("vv", "Об'єм кіля Vv", r.vv, c.vv),
        Criterion("spiral_b", "Спіральна стійкість B", r.spiral_b, c.spiral_b),
        Criterion("wing_loading", "Навантаження на крило", r.wing_loading, c.wing_loading, "г/дм²"),
        Criterion("stall_speed", "Швидкість зриву", r.v_stall, c.stall_speed, "м/с"),
        Criterion("ballast_fraction", "Частка баласту", ballast_fraction, c.ballast_fraction),
        Criterion("spar", "Міцність лонжерона", spar_ok, Range(min=1.0)),
    ]


# ------------------------------------------------------------ корекція


def _mid(rng: Range, value: float) -> float:
    lo = rng.min if rng.min is not None else value
    hi = rng.max if rng.max is not None else value
    if rng.min is not None and rng.max is not None:
        return 0.5 * (lo + hi)
    return lo if rng.min is not None else hi


def _scaled(d: dict, keys: tuple[str, ...], k: float) -> None:
    for key in keys:
        d[key] = d[key] * k


def _scale_stab(d: dict, k: float, elevator_fraction: float) -> None:
    """Масштаб стабілізатора зі збереженням положення шарніра руля висоти:
    інакше шарнір з'їжджає вперед і руль висоти опиняється над фюзеляжем."""
    hinge = d["x_le"] + (1 - elevator_fraction) * d["root_chord"]
    _scaled(d, ("span", "root_chord", "tip_chord"), k)
    d["x_le"] = hinge - (1 - elevator_fraction) * d["root_chord"]


def correct(
    original: ProjectSpec, project: Project, crits: list[Criterion], st: SizingState
) -> tuple[Project | None, list[Change], list[str]]:
    """Одна дозволена зміна параметрів за критеріями, що не виконуються."""
    sz = project.settings.sizing
    spec = project.spec.model_dump()
    changes: list[Change] = []
    suggestions: list[str] = []
    failing = {c.key: c for c in crits if not c.ok}

    def scale(
        key: str, current: float, base: float, wanted: float, limits: Range, label: str, apply
    ) -> None:  # noqa: ANN001
        lo = (limits.min or 0.0) * base
        hi = (limits.max or math.inf) * base
        new = min(max(current * wanted, lo), hi)
        if abs(new - current) > 1e-6 * base:
            apply(new / current)
            changes.append(Change(label, current, new, failing[key].title))
        else:
            suggestions.append(f"{failing[key].title}: досягнуто межі зміни ({label})")

    if "vh" in failing:
        cr = failing["vh"]
        k = math.sqrt(_mid(cr.range, cr.value) / cr.value)
        scale(
            "vh",
            spec["tail"]["stabilizer"]["span"],
            original.tail.stabilizer.span,
            k,
            sz.stab_scale,
            "розмах стабілізатора, мм",
            lambda f: _scale_stab(
                spec["tail"]["stabilizer"], f, project.settings.tail.elevator_chord_fraction
            ),
        )
    if "vv" in failing:
        cr = failing["vv"]
        k = math.sqrt(_mid(cr.range, cr.value) / cr.value)
        scale(
            "vv",
            spec["tail"]["fin"]["span"],
            original.tail.fin.span,
            k,
            sz.fin_scale,
            "висота кіля, мм",
            lambda f: _scaled(spec["tail"]["fin"], ("span", "root_chord", "tip_chord"), f),
        )
    need = 1.0
    for key in ("wing_loading", "stall_speed"):
        if key in failing:
            cr = failing[key]
            ratio = cr.value / cr.range.max if cr.range.max else 1.0
            need = max(need, (ratio if key == "wing_loading" else ratio**2) * 1.03)
    if need > 1.0:
        key = "wing_loading" if "wing_loading" in failing else "stall_speed"

        def chords(f: float) -> None:
            spec["wing"]["root_chord"] *= f
            for p in spec["wing"]["panels"]:
                p["tip_chord"] *= f

        scale(
            key,
            spec["wing"]["root_chord"],
            original.wing.root_chord,
            need,
            sz.chord_scale,
            "коренева хорда крила, мм",
            chords,
        )

    if "spiral_b" in failing:
        cr = failing["spiral_b"]
        # B лінійний за поліедром: B = Γ · l_v / (b·CL); при Γ = 0 відношення B/Γ не визначене
        per_deg = st.aero.spiral_b_per_deg
        need_g = (cr.range.min or 0.0) / per_deg if per_deg > 0 else float("nan")
        suggestions.append(
            f"{cr.title} {cr.value:.1f} < {cr.describe_range()}: потрібен ефективний поліедр ≈ "
            f"{need_g:.1f}° (зараз {st.aero.dihedral_effective_deg:.1f}°) — збільште V вух"
        )
    if "spar" in failing:
        sp = st.spar
        mw = project.settings.parts.min_web
        strong = sp.min_margin >= 0 and (sp.min_web_margin is None or sp.min_web_margin >= 0)
        if sp.approx:
            n = project.settings.structure.load_factor
            suggestions.append(
                f"крило з XPS (наближено): запас {sp.min_margin:+.0%}"
                + (f", стінка {sp.min_web_margin:+.0%}" if sp.min_web_margin is not None else "")
                + f" при n = {n:g}. Для запуску з руки звичайно n = 3–4 "
                "(settings → structure.load_factor); інакше — товщий профіль, ширша хорда "
                "або ще шар скотчу вздовж розмаху. Уточніть міцність тестом балки"
            )
        elif strong and not sp.fits:
            # міцності досить — не вміщується по висоті профілю
            suggestions.append(
                f"лонжерон міцний (запас {sp.min_margin:+.0%}), але між пазами полиць у нервюрах "
                f"лишається {sp.min_rib_web:.1f} мм < {mw:g}: збільште кінцеву хорду, візьміть "
                "товщий профіль на законцівці або тоншу обшивку D-box"
            )
        else:
            opts = propose_caps(project, st.assembly.wing, st.balance.mass)
            if opts:
                suggestions.append(
                    f"лонжерон не проходить: візьміть {opts[0][0]} (найлегша з тих, що проходять)"
                )
            else:
                suggestions.append(
                    "лонжерон не проходить, і жодна рейка з materials не підходить ні за міцністю, "
                    "ні за висотою в нервюрах"
                )
    if "ballast_fraction" in failing:
        suggestions.append(
            f"баласту {st.balance.ballast:.0f} г ({failing['ballast_fraction'].value:.0%}): "
            "подовжте ніс, полегште хвіст або візьміть важчий акумулятор"
        )
    if "static_margin" in failing:
        suggestions += list(st.balance.warnings) or ["статичний запас не досягнуто балансуванням"]

    if not changes:
        return None, changes, suggestions
    new_spec = ProjectSpec.model_validate(spec)
    new_spec._control_notes = project.spec.control_notes
    return replace(project, spec=new_spec), changes, suggestions


def run_sizing(project: Project, library: AirfoilLibrary) -> SizingResult:
    sections = SectionCache(project)
    original = project.spec
    log: list[Iteration] = []
    changes: list[Change] = []
    suggestions: list[str] = []
    nose = None
    for round_no in range(project.settings.sizing.max_corrections + 1):
        if project.spec.free_flight and project.settings.free_flight.fit_nose:
            # ніс — перед кожним раундом: корекції оперення зсувають ЦТ
            project, nose = fit_nose(project, make_ballast_probe(library, sections, converge))
        st = converge(project, library, sections, round_no, log)
        crits = evaluate(project, st)
        if all(c.ok for c in crits):
            suggestions = []
            break
        new_project, ch, sugg = correct(original, project, crits, st)
        suggestions = sugg
        if new_project is None:
            break
        changes += ch
        project = new_project
        sections = (
            SectionCache(project) if new_project.settings is not project.settings else sections
        )
    warnings = []
    if nose is not None and nose.note:
        warnings.append(nose.note)
    if not st.converged:
        warnings.append("ітерації маси/швидкості не зійшлися за max_iterations")
    return SizingResult(
        project,
        st,
        tuple(crits),
        tuple(changes),
        tuple(log),
        tuple(suggestions),
        tuple(warnings),
        nose,
    )
