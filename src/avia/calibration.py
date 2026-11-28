"""Калібрування за фактичними вимірами (calibration.yaml).

Вимір завжди порівнюється з прогнозом моделі *до* калібрування — так видно похибку
програми. Потім коефіцієнти уточнюються, і проєкт рахується наново:

- гребінка: ``fit_clearance`` = підпис найкращого паза; kerf += 10.00 − ширина шипа;
- зважені деталі: густина матеріалу × (факт / прогноз), сумарно по матеріалу;
- зважені вузли без обтяжки: частка клею = факт / маса дерева − 1;
- готова модель: різниця маси після уточнення густин і клею віддається обтяжці;
- ЦТ моделі — лише порівняння;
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


@dataclass(frozen=True)
class Comparison:
    item: str
    predicted: float
    measured: float
    unit: str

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
                    f"{m.id}: fit_clearance, мм", laser.fit_clearance, c.best_clearance, "гребінка"
                )
            )
            laser = laser.model_copy(update={"fit_clearance": c.best_clearance})
        if c.tab_width is not None:
            comps.append(Comparison(f"{m.id}: шип-зразок", TAB_WIDTH, c.tab_width, "мм"))
            kerf = max(0.0, laser.kerf + (TAB_WIDTH - c.tab_width))
            if abs(kerf - laser.kerf) > 1e-9:
                adj.append(Adjustment(f"{m.id}: kerf, мм", laser.kerf, kerf, "шип-зразок"))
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
        comps.append(Comparison(f"деталі {', '.join(w.parts)} ×{w.count}", predicted, w.mass, "г"))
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
            Adjustment(f"{mid}: густина, кг/м³", m.density, m.density * ratio, "зважені деталі")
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
        comps.append(Comparison(f"вузол «{a.name}» (без обтяжки)", predicted, a.mass, "г"))
        glue_meas += a.mass
        glue_pred += wood
    glue = build.glue_factor
    if glue_pred > 0:
        glue = max(0.0, glue_meas / glue_pred - 1)
        adj.append(Adjustment("частка клею", build.glue_factor, glue, "зважені вузли"))

    # ---- готова модель → обтяжка; ЦТ — порівняння
    covering = build.covering_g_per_dm2
    if cal.model is not None:
        pred_no_ballast = st.balance.mass - st.balance.ballast
        comps.append(
            Comparison(
                "модель без баласту", pred_no_ballast, cal.model.mass - cal.model.ballast, "г"
            )
        )
        if cal.model.ballast or st.balance.ballast:
            comps.append(Comparison("баласт", st.balance.ballast, cal.model.ballast, "г"))
        wood = wood_mass({"wing", "fuselage", "tail"})
        cover_mass = sum(i.mass for i in items if i.group == "covering")
        comp_mass = sum(i.mass for i in items if i.group == "components")
        if cover_mass > 0 and covering > 0:
            area_dm2 = cover_mass / covering
            rest = cal.model.mass - cal.model.ballast - wood * (1 + glue) - comp_mass
            new_cov = max(0.0, rest / area_dm2)
            adj.append(Adjustment("обтяжка, г/дм²", covering, new_cov, "маса готової моделі"))
            covering = new_cov
        if cal.model.cg_x is not None:
            comps.append(
                Comparison("ЦТ готової моделі, x", float(st.balance.cg[0]), cal.model.cg_x, "мм")
            )
    if glue != build.glue_factor or covering != build.covering_g_per_dm2:
        settings = settings.model_copy(
            update={
                "build": build.model_copy(
                    update={"glue_factor": glue, "covering_g_per_dm2": covering}
                )
            }
        )

    # ---- польоти → поправка NP
    if cal.flight is not None:
        mac = st.aero.wing.mac
        x_pred = float(st.balance.cg[0])
        comps.append(Comparison("ЦТ після польотів, x", x_pred, cal.flight.cg_x, "мм"))
        bias = settings.aero.np_bias - (cal.flight.cg_x - x_pred) / mac
        adj.append(
            Adjustment("поправка NP (частка САХ)", settings.aero.np_bias, bias, "ЦТ після польотів")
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
