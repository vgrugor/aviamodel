"""Калібрування за фактичними вимірами (calibration.yaml).

Вимір завжди порівнюється з прогнозом моделі *до* калібрування — так видно похибку
програми. Потім коефіцієнти уточнюються, і проєкт рахується наново:

- гребінка: ``fit_clearance`` = підпис найкращого паза; kerf += 10.00 − ширина шипа;
- зважені деталі: густина матеріалу × (факт / прогноз), сумарно по матеріалу;
- зважені вузли без обтяжки: частка клею = факт / маса дерева − 1;
- готова модель: різниця маси після уточнення густин і клею віддається обтяжці;
- ЦТ моделі — лише порівняння;
- пробний згин обшивки: глибини низу й верху (``foam.skin_neutral_depth_lower`` /
  ``_upper``) — низ за зсувом лінії згину від носка, верх за рештою розбіжності кінців
  (без запасу верху за ЗК, ``foam.skin_te_allowance_upper``);
  крок на 1 мм — чисельна похідна розгортки (``bend_kit.side_per_mm``);
- ЦТ після польотів: поправка NP (``aero.np_bias``) на різницю з прогнозом. Припущення:
  модель підігнано до тієї самої поведінки, що й цільовий статичний запас.

Файли проєкту не змінюються: уточнені значення діють у пам'яті й показуються у звіті.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fnmatch import fnmatch

from .config import Project
from .config.models import SheetMaterial
from .mass import MassItem
from .parts2d.comb import TAB_WIDTH
from .sizing import SizingResult


def beam_foam_strength(
    project: Project, t: float, span: float, width: float, load_g: float
) -> tuple[float, bool]:
    """Міцність піни на стиск з тесту балки (МПа) і чи мав би першим порватися скотч.

    Три точки: M = P·L/4. Переріз — піна t×b і скотч знизу; нейтральна вісь і EI з
    приведенням за модулями; руйнування — зминання верхнього шару піни: σ = E_f·ε_верх.
    """
    fs, tp = project.settings.foam, project.settings.tape
    ef, et, tt, b = fs.modulus, tp.modulus, tp.thickness, width
    m = load_g * 1e-3 * 9.80665 * span / 4
    ea_f, ea_t = ef * t * b, et * tt * b
    z_na = (ea_f * t / 2 + ea_t * (-tt / 2)) / (ea_f + ea_t)
    ei = ef * (b * t**3 / 12 + t * b * (t / 2 - z_na) ** 2) + et * (
        b * tt**3 / 12 + tt * b * (z_na + tt / 2) ** 2
    )
    eps_top = m * (t - z_na) / ei
    eps_bot = m * (z_na + tt) / ei
    tape_limit = tp.tensile_n_per_cm / (10 * tt) / et
    return ef * eps_top, eps_bot > tape_limit


@dataclass(frozen=True)
class Comparison:
    item: str
    predicted: float
    measured: float
    unit: str
    stage: str = ""
    """Етап калібрування: comb, beam, weighed, assemblies, model, flight (для інтерфейсу)."""

    @property
    def error(self) -> float:
        """Відносна похибка прогнозу (прогноз − факт) / факт."""
        return (self.predicted - self.measured) / self.measured if self.measured else 0.0


@dataclass(frozen=True)
class Adjustment:
    parameter: str
    before: float
    after: float
    source: str
    stage: str = ""


@dataclass(frozen=True)
class CalibrationReport:
    comparisons: tuple[Comparison, ...]
    adjustments: tuple[Adjustment, ...]
    notes: tuple[str, ...]


def _match(pid: str, patterns: list[str]) -> bool:
    base = pid.rsplit(".", 1)[0]
    return any(fnmatch(pid, p) or fnmatch(base, p) for p in patterns)


def calibrate(project: Project, before: SizingResult) -> tuple[Project, CalibrationReport]:
    cal = project.calibration
    if cal is None:
        return project, CalibrationReport((), (), ())
    comps: list[Comparison] = []
    adj: list[Adjustment] = []
    notes: list[str] = []
    materials = dict(project.materials)
    settings = project.settings
    st = before.state
    asm = st.assembly
    items: list[MassItem] = list(st.balance.items)

    # ---- гребінка
    for c in cal.comb:
        m = materials[c.material]
        if not isinstance(m, SheetMaterial):
            notes.append(f"{c.material}: не листовий матеріал — гребінку пропущено")
            continue
        laser = m.laser
        if c.best_clearance is not None and c.best_clearance != laser.fit_clearance:
            adj.append(
                Adjustment(
                    f"{m.id}: fit_clearance, мм",
                    laser.fit_clearance,
                    c.best_clearance,
                    "гребінка",
                    "comb",
                )
            )
            laser = laser.model_copy(update={"fit_clearance": c.best_clearance})
        if c.tab_width is not None:
            comps.append(Comparison(f"{m.id}: шип-зразок", TAB_WIDTH, c.tab_width, "мм", "comb"))
            kerf = max(0.0, laser.kerf + (TAB_WIDTH - c.tab_width))
            if abs(kerf - laser.kerf) > 1e-9:
                adj.append(Adjustment(f"{m.id}: kerf, мм", laser.kerf, kerf, "шип-зразок", "comb"))
                laser = laser.model_copy(update={"kerf": kerf})
        materials[m.id] = m.model_copy(update={"laser": laser})

    # ---- зважені деталі → густини
    parts = {p.id: p for p in asm.parts()}
    by_material: dict[str, list[float]] = {}
    for w in cal.weighed:
        chosen = [p for pid, p in parts.items() if _match(pid, w.parts)]
        if not chosen:
            notes.append(f"зважування {w.parts}: деталей не знайдено")
            continue
        mats = {p.material for p in chosen}
        per_piece = []
        for p in chosen:
            m = project.materials[p.material]
            assert isinstance(m, SheetMaterial)
            per_piece.append(p.outline.area * m.thickness.measured * m.density * 1e-6)
        total_qty = sum(p.quantity for p in chosen)
        if w.count == total_qty:  # зважено всі копії відібраних деталей
            predicted = sum(m * p.quantity for m, p in zip(per_piece, chosen, strict=True))
        else:  # частина копій: середня деталь × кількість
            predicted = sum(per_piece) / len(per_piece) * w.count
        comps.append(
            Comparison(f"деталі {', '.join(w.parts)} ×{w.count}", predicted, w.mass, "г", "weighed")
        )
        if len(mats) == 1:
            acc = by_material.setdefault(mats.pop(), [0.0, 0.0])
            acc[0] += w.mass
            acc[1] += predicted
        else:
            notes.append(f"зважування {w.parts}: різні матеріали — густину не уточнено")
    ratios: dict[str, float] = {}
    for mid, (meas, pred) in by_material.items():
        m = materials[mid]
        ratio = meas / pred
        ratios[mid] = ratio
        adj.append(
            Adjustment(
                f"{mid}: густина, кг/м³", m.density, m.density * ratio, "зважені деталі", "weighed"
            )
        )
        materials[mid] = m.model_copy(update={"density": m.density * ratio})

    def wood_mass(groups: set[str], calibrated: bool = True) -> float:
        """Маса дерева груп; ``calibrated`` — з уточненими густинами листових деталей."""
        total = 0.0
        for i in items:
            if i.group not in groups:
                continue
            base = i.id.rsplit("-", 1)[0] if i.id.endswith(("-R", "-L")) else i.id
            mat = parts[base].material if base in parts else None
            total += i.mass * (ratios.get(mat, 1.0) if calibrated else 1.0)
        return total

    # ---- вузли → клей
    build = settings.build
    glue_meas = glue_pred = 0.0
    for a in cal.assemblies:
        wood = wood_mass(set(a.groups))
        predicted = wood_mass(set(a.groups), calibrated=False) * (1 + build.glue_factor)
        comps.append(
            Comparison(f"вузол «{a.name}» (без обтяжки)", predicted, a.mass, "г", "assemblies")
        )
        glue_meas += a.mass
        glue_pred += wood
    glue = build.glue_factor
    if glue_pred > 0:
        glue = max(0.0, glue_meas / glue_pred - 1)
        adj.append(
            Adjustment("частка клею", build.glue_factor, glue, "зважені вузли", "assemblies")
        )

    # ---- готова модель → обтяжка; ЦТ — порівняння
    covering = build.covering_g_per_dm2
    if cal.model is not None:
        pred_no_ballast = st.balance.mass - st.balance.ballast
        comps.append(
            Comparison(
                "модель без баласту",
                pred_no_ballast,
                cal.model.mass - cal.model.ballast,
                "г",
                "model",
            )
        )
        if cal.model.ballast or st.balance.ballast:
            comps.append(Comparison("баласт", st.balance.ballast, cal.model.ballast, "г", "model"))
        wood = wood_mass({"wing", "fuselage", "tail"})
        cover_mass = sum(i.mass for i in items if i.group == "covering")
        comp_mass = sum(i.mass for i in items if i.group == "components")
        if cover_mass > 0 and covering > 0:
            area_dm2 = cover_mass / covering
            rest = cal.model.mass - cal.model.ballast - wood * (1 + glue) - comp_mass
            new_cov = max(0.0, rest / area_dm2)
            adj.append(
                Adjustment("обтяжка, г/дм²", covering, new_cov, "маса готової моделі", "model")
            )
            covering = new_cov
        if cal.model.cg_x is not None:
            comps.append(
                Comparison(
                    "ЦТ готової моделі, x", float(st.balance.cg[0]), cal.model.cg_x, "мм", "model"
                )
            )
    if glue != build.glue_factor or covering != build.covering_g_per_dm2:
        settings = settings.model_copy(
            update={
                "build": build.model_copy(
                    update={"glue_factor": glue, "covering_g_per_dm2": covering}
                )
            }
        )

    # ---- пробний згин обшивки → глибини (низ, верх), на яких лист зберігає довжину
    if cal.bend_tests and project.spec.wing.construction.value == "foam_wrap":
        from .airfoil import AirfoilLibrary
        from .geometry import build_wing
        from .parts2d.bend_kit import side_per_mm, test_station
        from .parts2d.wrap_skin import neutral_depths

        wing = build_wing(project, AirfoilLibrary.for_project(project))
        st = test_station(project, wing)
        if st is None:
            notes.append("пробний згин: немає проміжної нервюри з виступами — пропущено")
        else:
            old_lo, old_up = neutral_depths(project)
            allow_now = project.settings.foam.skin_te_allowance_upper
            allows = [
                allow_now if bt.te_allowance_upper is None else bt.te_allowance_upper
                for bt in cal.bend_tests
            ]
            found_lo, found_up = [], []
            for bt, allow in zip(cal.bend_tests, allows, strict=True):
                cut_lo = next(v for v in (bt.depth_lower, bt.depth, old_lo) if v is not None)
                cut_up = next(v for v in (bt.depth_upper, bt.depth, old_up) if v is not None)
                k_lo, k_up = side_per_mm(project, wing, st, cut_lo, cut_up)
                # зайва довжина: низ (виступ → згин) — лінія згину за носком на верху; верх
                # (згин → ЗК) — решта розбіжності кінців: Δ = зайве низу + зайве верху +
                # запас верху за ЗК (його вирізано свідомо)
                e_lo = bt.fold_offset or 0.0
                e_up = bt.delta - allow - e_lo
                found_lo.append(cut_lo + e_lo * k_lo)
                found_up.append(cut_up + e_up * k_up)
            new_lo = min(2.0, max(0.0, sum(found_lo) / len(found_lo)))
            new_up = min(2.0, max(0.0, sum(found_up) / len(found_up)))
            n = len(cal.bend_tests)
            comps.append(
                Comparison(
                    "розбіжність кінців обшивки після згину",
                    sum(allows) / n,
                    sum(bt.delta for bt in cal.bend_tests) / n,
                    "мм",
                    "bend",
                )
            )
            offsets = [bt.fold_offset for bt in cal.bend_tests if bt.fold_offset is not None]
            if offsets:
                comps.append(
                    Comparison(
                        "лінія згину від носка (за носок на верх +)",
                        0.0,
                        sum(offsets) / len(offsets),
                        "мм",
                        "bend",
                    )
                )
                adj.append(
                    Adjustment(
                        "глибина згину низу обшивки, товщин", old_lo, new_lo, "пробний згин", "bend"
                    )
                )
            else:
                new_lo = old_lo  # без виміру лінії згину нижню половину не чіпаємо
            adj.append(
                Adjustment(
                    "глибина згину верху обшивки, товщин", old_up, new_up, "пробний згин", "bend"
                )
            )
            settings = settings.model_copy(
                update={
                    "foam": settings.foam.model_copy(
                        update={
                            "skin_neutral_depth_lower": new_lo,
                            "skin_neutral_depth_upper": new_up,
                        }
                    )
                }
            )

    # ---- тест балки → міцність піни на стиск
    if cal.beam_tests:
        found = []
        for bt in cal.beam_tests:
            m = materials.get(bt.material)
            if not isinstance(m, SheetMaterial):
                notes.append(f"тест балки: '{bt.material}' не листовий матеріал — пропущено")
                continue
            sigma, tape_broke = beam_foam_strength(
                project, m.thickness.measured, bt.span, bt.width, bt.load
            )
            found.append(sigma)
            if tape_broke:
                notes.append(
                    f"тест балки {bt.material}: за розрахунком скотч розірвався б раніше за піну — "
                    "перевірте, що скотч знизу, і його міцність у settings.tape"
                )
        if found:
            old = settings.structure.compressive_strength.get("foam", 0.0)
            new = sum(found) / len(found)
            comps.append(Comparison("міцність піни на стиск", old, new, "МПа", "beam"))
            adj.append(Adjustment("міцність піни на стиск, МПа", old, new, "тест балки", "beam"))
            strength = {**settings.structure.compressive_strength, "foam": new}
            settings = settings.model_copy(
                update={
                    "structure": settings.structure.model_copy(
                        update={"compressive_strength": strength}
                    )
                }
            )

    # ---- польоти → поправка NP
    if cal.flight is not None:
        mac = st.aero.wing.mac
        x_pred = float(st.balance.cg[0])
        comps.append(Comparison("ЦТ після польотів, x", x_pred, cal.flight.cg_x, "мм", "flight"))
        bias = settings.aero.np_bias - (cal.flight.cg_x - x_pred) / mac
        adj.append(
            Adjustment(
                "поправка NP (частка САХ)",
                settings.aero.np_bias,
                bias,
                "ЦТ після польотів",
                "flight",
            )
        )
        settings = settings.model_copy(
            update={"aero": settings.aero.model_copy(update={"np_bias": bias})}
        )
        notes.append(
            "поправку NP взято з припущення, що модель підігнано до тієї самої поведінки, "
            "що й цільовий статичний запас"
        )

    new = replace(project, materials=materials, settings=settings)
    return new, CalibrationReport(tuple(comps), tuple(adj), tuple(notes))


GROUP_BY_PREFIX = {"W": "wing", "F": "fuselage", "T": "tail"}


def predictions(project: Project, before: SizingResult) -> dict:
    """Прогноз до калібрування — для порівняння з вагами в інтерфейсі (``out/parts.json``).

    ``parts`` — кожна листова деталь: id, матеріал, кількість, маса однієї копії, г (як у
    моделі мас), група; ``assemblies`` — маса вузлів крила, фюзеляжу й оперення без
    обтяжки, з клеєм (як прогноз для ``assemblies`` у калібруванні)."""
    from .mass.model import _sheet_mass

    st = before.state
    out_parts = []
    for p in st.assembly.parts():
        m = project.materials[p.material]
        one = (
            _sheet_mass(project, p) / p.quantity
            if isinstance(m, SheetMaterial) and p.quantity
            else None
        )
        out_parts.append(
            {
                "id": p.id,
                "material": p.material,
                "quantity": p.quantity,
                "mass": one,
                "group": GROUP_BY_PREFIX.get(p.id[:1], "other"),
            }
        )
    glue = project.settings.build.glue_factor
    groups = {
        g: sum(i.mass for i in st.balance.items if i.group == g) * (1 + glue)
        for g in ("wing", "fuselage", "tail")
    }
    return {"parts": out_parts, "assemblies": groups, "glue_factor": glue}
