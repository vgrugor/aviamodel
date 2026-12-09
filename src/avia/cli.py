"""Командний рядок: ``avia design project.yaml``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .airfoil import (
    AirfoilLibrary,
    PolarRequest,
    XfoilError,
    check_project_airfoils,
    compute_polar,
)
from .calibration import calibrate, predictions
from .config import ConfigError, Issue, load_project
from .config.models import SheetMaterial, WingConstruction
from .export.bom import cut_list, stock_plan, write_bom
from .export.dxf import SheetLayout, write_sheet_dxf
from .export.model3d import write_model
from .export.report import ReportData, write_report
from .export.viewer import write_viewer
from .mass import by_group
from .model3d import assign_steps, build_bodies, find_collisions, step_titles
from .nesting import place_single, split_for_sheet, stack_vertical
from .nesting.groups import assign_groups, group_order, group_title
from .nesting.layout import nest
from .parts2d import (
    make_comb,
    make_rib,
    make_tab_sample,
)
from .parts2d.joint_lift import joint_lifts
from .sizing import run_sizing
from .structure.dowels import check_dowels, dowel_warnings
from .structure.joint_keys import check_joint_keys, key_warnings


def _report(issues: list[Issue]) -> int:
    print(f"Помилки у вхідних файлах ({len(issues)}):", file=sys.stderr)
    for issue in issues:
        print(f"  • {issue}", file=sys.stderr)
    return 2


def _design(args: argparse.Namespace) -> int:
    """Повний цикл: ітерація розмірів і автокорекція → деталі → DXF → підсумок."""
    try:
        project = load_project(args.project)
    except ConfigError as e:
        return _report(e.issues)
    library = AirfoilLibrary.for_project(project)
    if issues := check_project_airfoils(project, library):
        return _report(issues)

    out = Path(args.out) if args.out else project.base_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    for stale in (
        "summary.json",
        "parts.json",
        "sheets.json",
    ):  # підсумки лише від успішного запуску
        (out / stale).unlink(missing_ok=True)
    print(f"Проєкт: {project.spec.name}")
    calib = None
    try:
        result = run_sizing(project, library)
        # прогноз мас деталей і вузлів до калібрування — для порівняння з вагами (інтерфейс)
        preds = predictions(project, result)
        if project.calibration is not None:
            # прогноз до калібрування → уточнення коефіцієнтів → перерахунок
            project, calib = calibrate(project, result)
            print(f"  калібрування: {len(calib.adjustments)} уточнень")
            for c in calib.comparisons:
                print(
                    f"    {c.item}: прогноз {c.predicted:.1f}, факт {c.measured:.1f} {c.unit} "
                    f"({c.error:+.0%})"
                )
            for ad in calib.adjustments:
                print(f"    {ad.parameter}: {ad.before:.4g} → {ad.after:.4g} ({ad.source})")
            result = run_sizing(project, library)
    except XfoilError as e:
        print(f"Помилка: {e}", file=sys.stderr)
        return 1

    st = result.state
    asm = st.assembly
    spec = result.project.spec
    a = st.aero
    print(f"  ітерацій: {len(result.iterations)}, корекцій: {len(result.changes)}")
    for ch in result.changes:
        print(f"    {ch.parameter}: {ch.before:.1f} → {ch.after:.1f} ({ch.reason})")
    re_root = f"{a.re_root_design:,.0f}".replace(",", " ")
    print(
        f"  розрахунковий режим: CL {a.cl_design:.2f}, V {a.v_design:.1f} м/с, "
        f"зниження {a.sink_design:.2f} м/с, якість {a.l_over_d:.1f}, Re корінь {re_root}"
    )
    print(
        f"  кути установки: крило {asm.wing_incidence_deg:.1f}°, стабілізатор "
        f"{asm.stab_incidence_deg:.1f}°, декаланж {a.decalage_deg:.1f}°"
    )
    print(
        f"  NP x = {st.x_np:.1f} мм, ЦТ x = {st.balance.cg[0]:.1f} мм "
        f"(від ПК кореня; запас {st.static_margin:.0%} САХ {a.wing.mac:.0f} мм)"
    )
    groups = {
        "wing": "крило",
        "fuselage": "фюзеляж",
        "tail": "оперення",
        "components": "компоненти",
        "covering": "обтяжка",
        "glue": "клей",
        "ballast": "баласт",
    }
    print(
        f"  маса {st.balance.mass:.0f} г: "
        + ", ".join(
            f"{groups.get(k, k)} {v:.0f}" for k, v in by_group(list(st.balance.items)).items()
        )
    )
    for cid, x in st.balance.positions.items():
        print(f"    {cid}: x = {x:.0f} мм")
    if result.nose is not None:
        n = result.nose
        print(
            f"  ніс: {n.length:.0f} мм від ПК крила (у project.yaml {n.original:.0f}), "
            f"баласт {st.balance.ballast:.1f} г у носовому відсіку"
        )
    tg = asm.tail
    if tg.stab.horn_hole is not None:
        for cs, name in ((tg.stab, "руль висоти"), (tg.fin, "руль напрямку")):
            print(
                f"  кабанчик ({name}): тяга в отвір {cs.horn_hole:g} мм → ±{cs.horn_throw:.0f}° "
                f"(потрібно ±{cs.throw_deg:g}°)"
            )
    print(f"  лонжерон {st.spar.material}: мін. запас {st.spar.min_margin:+.0%}")
    if st.spar.approx:
        print(f"    ⚠️ {st.spar.note}")
    keys = check_joint_keys(result.project, asm.wing, st.balance.mass)
    if keys:
        print("  ключі стику: " + ", ".join(f"{c.key} {c.margin:+.0%} ({c.weakest})" for c in keys))

    print("  критерії:")
    for c in result.criteria:
        mark = "✅" if c.ok else "❌"
        value = ("проходить" if c.ok else "не проходить") if c.key == "spar" else f"{c.value:.3g}"
        rng = "" if c.key == "spar" else f" (норма {c.describe_range()} {c.unit}".rstrip() + ")"
        print(f"    {mark} {c.title}: {value}{rng}")
    for sug in result.suggestions:
        print(f"  порада: {sug}")

    margin = project.settings.nesting.sheet_margin
    warnings = list(result.warnings) + list(asm.notes) + list(asm.wing.warnings)
    warnings += list(asm.fuselage.warnings)
    warnings += list(asm.tail.warnings) + list(st.spar.warnings) + list(st.balance.warnings)
    min_web = project.settings.parts.min_web
    for part in asm.parts():
        warnings += part.warnings
    warnings += key_warnings(keys)
    dowels = check_dowels(result.project, asm.fuselage, asm.fuselage_parts)
    warnings += dowel_warnings(dowels, result.project.settings.fuselage.band_tension)
    # розкладка: усе разом за матеріалом або окремо за групами складання (grouped-nesting)
    group_by = project.settings.nesting.group_by
    if group_by == "auto":
        foam = spec.wing.construction is WingConstruction.foam_wrap
        group_by = "assembly" if foam else "none"
    groups = assign_groups(asm) if group_by == "assembly" else {"": asm.parts()}
    sheets = []
    split_ids: set[str] = set()
    for group in sorted(groups, key=group_order):
        pieces = []
        for part in groups[group]:
            material = result.project.materials[part.material]
            assert isinstance(material, SheetMaterial)
            split = split_for_sheet(
                part,
                material,
                spec.laser.bed,
                margin,
                min_web,
                project.settings.nesting.part_spacing,
            )
            if len(split) > 1:
                split_ids.add(part.id)
            pieces += split
        sheets += nest(result.project, pieces, group)
    n_split = len(split_ids)
    sheets_dir = out / "sheets"
    for stale in sheets_dir.glob("*.dxf"):
        stale.unlink()  # листи попередніх запусків
    for sheet in sheets:
        write_sheet_dxf(
            SheetLayout(sheet.width, sheet.height, sheet.parts, sheet.kerf),
            sheets_dir / f"{sheet.name}.dxf",
        )
    _write_json(
        out / "sheets.json",
        [
            {
                "name": sh.name,
                "group": sh.group,
                "title": group_title(sh.group),
                "material": sh.material,
                "parts": sorted({p.id for p in sh.parts}),
                "count": len(sh.parts),
                "blank": [round(v, 1) for v in sh.blank],
                "utilization": round(sh.utilization, 3),
            }
            for sh in sheets
        ],
    )
    items = cut_list(asm.wing, asm.tail)
    write_bom(out / "bom.csv", result.project, sheets, items)
    plan = stock_plan(result.project, items)

    n_parts = sum(p.quantity for p in asm.parts())
    print(f"  деталей: {len(asm.parts())} типів, {n_parts} шт.", end="")
    print(f"; розрізано зі стиками: {n_split}" if n_split else "")
    n_groups = len({s.group for s in sheets if s.group})
    by_groups = f", {n_groups} груп складання" if n_groups else ""
    print(f"  розкладка: {len(sheets)} DXF (зон листа){by_groups} → {sheets_dir}")
    for mid in sorted({s.material for s in sheets}):
        own = [s for s in sheets if s.material == mid]
        n_phys = len({(s.group, s.index) for s in own})
        m = result.project.materials[mid]
        util = sum(s.used_area for s in own) / (n_phys * m.size.length * m.size.width)
        zones = f", {len(own)} заходів лазера" if len(own) != n_phys else ""
        print(f"    {mid}: {n_phys} лист(ів){zones}, використано {util:.0%} площі")
    if n_groups:
        print("  групи (заготовки, мм):")
        for g in sorted({sh.group for sh in sheets}, key=group_order):
            own = [sh for sh in sheets if sh.group == g]
            blanks = ", ".join(f"{sh.material} {sh.blank[0]:.0f}×{sh.blank[1]:.0f}" for sh in own)
            print(f"    {g} ({group_title(g).lower()}): {blanks}")
    if plan:
        print(
            "  рейки (cut-list → bom.csv): "
            + ", ".join(f"{mid} ×{len(b)}" for mid, b in sorted(plan.items()))
        )
    bodies = build_bodies(asm)
    unchecked: list[tuple[str, str]] = []
    collisions = find_collisions(bodies, failed=unchecked)
    if unchecked:
        warnings.append(
            f"колізії не перевірено для {len(unchecked)} пар деталей (некоректна сітка): "
            + ", ".join(f"{a} × {b}" for a, b in unchecked[:5])
        )
    order = spec.assembly
    steps = assign_steps(
        bodies, [(s.pattern, s.step) for s in order.steps], spec.wing.construction, spec.free_flight
    )
    titles = step_titles(order.titles, spec.wing.construction, spec.free_flight)
    lifts = joint_lifts(asm.wing) if spec.wing.construction.value == "foam_wrap" else []
    if lifts and 3 in titles and 3 not in (order.titles or {}):
        titles[3] += (
            " ("
            + "; ".join(f"{j.raised} над столом: ПК {j.le:.0f} мм, ЗК {j.te:.0f} мм" for j in lifts)
            + ")"
        )
    glb = write_model(out, result.project, bodies, steps, titles, collisions)
    viewer = write_viewer(out, glb, spec.name)
    print(f"  3D: {len(bodies)} тіл, {len(set(steps.values()))} кроків збирання → {glb}")
    print(f"    переглядач: {viewer}")
    if collisions:
        print(f"    ❌ колізій: {len(collisions)}")
        for c in collisions[:20]:
            print(f"      {c.a} × {c.b}: проникнення {c.depth:.2f} мм")
    else:
        print("    ✅ колізій немає")
    for rod in asm.tail.pushrods:
        print(f"    тяга {rod.id}: {rod.length:.0f} мм")
    report = write_report(
        out,
        ReportData(
            result,
            sheets,
            plan,
            items,
            collisions,
            titles,
            warnings,
            n_split,
            calib,
            tuple(dowels),
            tuple(keys),
        ),
    )
    print(f"  звіт: {report}")
    for warning in dict.fromkeys(warnings):
        print(f"Попередження: {warning}", file=sys.stderr)
    code = 3 if collisions or not result.ok else 0
    _write_summary(out, result, collisions, list(dict.fromkeys(warnings)), code, calib)
    _write_json(out / "parts.json", preds)
    if collisions:
        print("Є колізії деталей — див. звіт і переглядач.", file=sys.stderr)
        return 3
    if not result.ok:
        print("Модель не проходить усі критерії — див. поради вище.", file=sys.stderr)
        return 3
    return 0


def _write_json(path: Path, data: object) -> None:
    import json

    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_summary(  # noqa: ANN001
    out: Path, result, collisions, warnings: list[str], code: int, calib=None
) -> None:
    """out/summary.json — підсумок для інтерфейсу (``avia serve``): критерії, попередження,
    поради, основні числа."""
    import json
    from dataclasses import asdict

    st = result.state
    data = {
        "name": result.project.spec.name,
        "ok": code == 0,
        "exit": code,
        "criteria": [
            {
                "key": c.key,
                "title": c.title,
                "value": float(c.value),
                "range": c.describe_range(),
                "unit": c.unit,
                "ok": bool(c.ok),
            }
            for c in result.criteria
        ],
        "mass": float(st.balance.mass),
        "ballast": float(st.balance.ballast),
        "cg_x": float(st.balance.cg[0]),
        "static_margin": float(st.static_margin),
        "v_design": float(st.aero.v_design),
        "l_over_d": float(st.aero.l_over_d),
        "collisions": [{"a": c.a, "b": c.b, "depth": float(c.depth)} for c in collisions],
        "joint_lifts": [asdict(j) for j in joint_lifts(result.state.assembly.wing)]
        if result.project.spec.wing.construction.value == "foam_wrap"
        else [],
        "warnings": warnings,
        "suggestions": list(result.suggestions),
        "calibration": {
            "comparisons": [
                {
                    "stage": c.stage,
                    "item": c.item,
                    "predicted": float(c.predicted),
                    "measured": float(c.measured),
                    "unit": c.unit,
                    "error": float(c.error),
                }
                for c in (calib.comparisons if calib else ())
            ],
            "adjustments": [
                {
                    "stage": a.stage,
                    "parameter": a.parameter,
                    "before": float(a.before),
                    "after": float(a.after),
                    "source": a.source,
                }
                for a in (calib.adjustments if calib else ())
            ],
            "notes": list(calib.notes) if calib else [],
        },
    }
    (out / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _rib(args: argparse.Namespace) -> int:
    """Tracer bullet: одна нервюра → DXF на листі матеріалу нервюр."""
    try:
        project = load_project(args.project)
    except ConfigError as e:
        return _report(e.issues)
    library = AirfoilLibrary.for_project(project)
    if issues := check_project_airfoils(project, library):
        return _report(issues)

    wing = project.spec.wing
    name = args.airfoil or wing.root_airfoil
    try:
        airfoil = library.get(name)
    except KeyError:
        return _report([Issue("--airfoil", "", f"профіль '{name}' не знайдено")])
    material = project.materials[wing.materials.rib]
    assert isinstance(material, SheetMaterial)  # гарантує перевірка ролей у config

    settings = project.settings
    rib = make_rib(
        args.id,
        material.id,
        airfoil,
        chord=args.chord or wing.root_chord,
        twist_deg=args.twist,
        label_height=settings.parts.engrave_text_height,
    )
    try:
        placed, (w, h) = place_single(
            rib, material, project.spec.laser.bed, settings.nesting.sheet_margin
        )
    except ValueError as e:
        print(f"Помилка: {e}", file=sys.stderr)
        return 1
    for warning in rib.warnings:
        print(f"Попередження: {warning}", file=sys.stderr)

    out = Path(args.out) if args.out else project.base_dir / "out" / f"rib-{args.id}.dxf"
    write_sheet_dxf(SheetLayout(w, h, (placed,), material.laser.kerf), out)
    print(f"Нервюра {args.id}: {airfoil.name}, хорда {args.chord or wing.root_chord:g} мм, ")
    print(f"  закрутка {args.twist:g}°, матеріал {material.id}, kerf {material.laser.kerf} мм")
    print(f"DXF: {out}")
    return 0


def _comb(args: argparse.Namespace) -> int:
    """Калібрувальна гребінка й шип-зразок для кожного листового матеріалу."""
    try:
        project = load_project(args.project)
    except ConfigError as e:
        return _report(e.issues)
    s = project.settings
    out_dir = Path(args.out) if args.out else project.base_dir / "out" / "comb"
    sheets = [m for m in project.materials.values() if isinstance(m, SheetMaterial)]
    if args.material:
        sheets = [m for m in sheets if m.id in args.material]
        missing = set(args.material) - {m.id for m in sheets}
        if missing:
            print(f"Помилка: немає листових матеріалів {sorted(missing)}", file=sys.stderr)
            return 1
    failed = 0
    for m in sheets:
        try:
            comb = make_comb(m, s.comb.delta, s.comb.step, s.parts.min_web)
            placed, (w, h) = stack_vertical(
                [comb, make_tab_sample(m)],
                m,
                project.spec.laser.bed,
                s.nesting.sheet_margin,
                s.nesting.part_spacing,
            )
        except ValueError as e:
            print(f"Помилка: {e}", file=sys.stderr)
            failed += 1
            continue
        path = write_sheet_dxf(
            SheetLayout(w, h, tuple(placed), m.laser.kerf), out_dir / f"comb-{m.id}.dxf"
        )
        print(f"{m.id}: t={m.thickness.measured} мм, kerf={m.laser.kerf} мм → {path}")
    if not args.material and project.spec.wing.construction is WingConstruction.foam_wrap:
        failed += _bend_kit(project, out_dir)
    if sheets and not failed:
        print(
            "Підберіть паз з найкращою посадкою: його підпис — fit_clearance. "
            "Виміряйте ширину шипа-зразка (номінал 10.00): kerf += 10.00 − виміряне."
        )
    return 1 if failed else 0


def _bend_kit(project, out_dir: Path) -> int:  # noqa: ANN001
    """Пробний набір згину обшивки: дві нервюри, шматок стінки й смужка розгортки
    (skin-unfold)."""
    from .geometry import build_wing
    from .parts2d.bend_kit import make_bend_kit

    s = project.settings
    wing = build_wing(project, AirfoilLibrary.for_project(project))
    kit = make_bend_kit(project, wing)
    if kit is None:
        print("Пробний згин: немає проміжної нервюри з виступами — набір не створено")
        return 0
    groups: dict[tuple[str, str], list] = {}
    for part in kit.frame:
        groups.setdefault(("bend-frame", part.material), []).append(part)
    groups.setdefault(("bend-skin", kit.strip.material), []).append(kit.strip)
    for (name, mid), parts in groups.items():
        m = project.materials[mid]
        placed, (w, h) = stack_vertical(
            parts, m, project.spec.laser.bed, s.nesting.sheet_margin, s.nesting.part_spacing
        )
        path = write_sheet_dxf(
            SheetLayout(w, h, tuple(placed), m.laser.kerf), out_dir / f"{name}-{m.id}.dxf"
        )
        print(f"пробний згин ({', '.join(q.id for q in parts)}): {path}")
    ribs = " і ".join(r.id for r in kit.ribs)
    word = "нервюри" if len(kit.ribs) > 1 else "нервюру"
    upper = (
        "верхні пази — на верхні виступи"
        if s.foam.upper_tabs
        else "верх притисніть до нервюр (верхніх виступів немає)"
    )
    allow = (
        f" (запас верху — {kit.te_allowance:g} мм: точна розгортка дає delta = "
        f"{kit.te_allowance:g})"
        if kit.te_allowance > 0
        else ""
    )
    print(
        f"Пробний згин: стінку — на нижню половину смужки (у паз, якщо є), {word} "
        f"{ribs} — у прорізи стінки й нижні пази, скотч як на обшивці, загнути по "
        f"носку; {upper}. Лінійкою: на скільки лінія згину лягла за носок на верх "
        "(fold_offset, на низ — мінус) і на скільки верхній кінець виходить за нижній біля "
        f"ЗК (delta, не доходить — мінус){allow} — у calibration.yaml → bend_tests: "
        f"delta: Δ, fold_offset: F, depth_lower: {kit.depth_lower:g}, "
        f"depth_upper: {kit.depth_upper:g}, te_allowance_upper: {kit.te_allowance:g}. "
        f"1 мм ≈ {kit.per_mm_lower:.3f} глибини низу, {kit.per_mm_upper:.3f} — верху."
    )
    return 0


def _polar(args: argparse.Namespace) -> int:
    """Поляра профілю через XFOIL (з кешем) і її ключові характеристики."""
    try:
        project = load_project(args.project)
    except ConfigError as e:
        return _report(e.issues)
    library = AirfoilLibrary.for_project(project)
    name = args.airfoil or project.spec.wing.root_airfoil
    try:
        airfoil = library.get(name)
    except KeyError:
        return _report([Issue("--airfoil", "", f"профіль '{name}' не знайдено")])
    a = project.settings.aero
    req = PolarRequest(
        re=args.re,
        ncrit=args.ncrit if args.ncrit is not None else a.ncrit,
        alpha_min=a.alpha_min,
        alpha_max=a.alpha_max,
        alpha_step=a.alpha_step,
    )
    try:
        polar = compute_polar(airfoil, req)
    except XfoilError as e:
        print(f"Помилка: {e}", file=sys.stderr)
        return 1
    clmax, a_clmax = polar.cl_max()
    cdmin, cl_cdmin = polar.cd_min()
    print(
        f"{airfoil.name}, Re={req.re:,.0f}, Ncrit={req.ncrit:g}: {len(polar)} точок".replace(
            ",", " "
        )
    )
    print(f"  CLmax  = {clmax:.3f} при α = {a_clmax:.1f}°")
    print(f"  CDmin  = {cdmin:.5f} при CL = {cl_cdmin:.2f}")
    print(f"  α0     = {polar.alpha_zero_lift():.2f}°")
    print(f"  CLα    = {polar.cl_alpha():.2f} 1/рад")
    if args.table:
        print("\n    α      CL       CD       CM")
        for row in zip(polar.alpha, polar.cl, polar.cd, polar.cm, strict=True):
            print("  {:5.1f}  {:6.3f}  {:7.5f}  {:7.4f}".format(*row))
    return 0


def _schema(args: argparse.Namespace) -> int:
    """JSON Schema вхідних файлів: підказки, автодоповнення й перевірка в редакторі YAML."""
    from .config.schema import FILES, add_modeline, schema_filename, write_schemas

    if args.project:
        base = Path(args.project)
        if base.is_file():
            base = base.parent
        out = Path(args.out) if args.out else base / ".avia" / "schema"
    else:
        base = None
        out = Path(args.out or "schemas")
    for p in write_schemas(out):
        print(f"схема: {p}")
    if base is None:
        return 0
    try:
        project = load_project(base / "project.yaml")
    except ConfigError as e:
        return _report(e.issues)
    files = project.spec.files
    targets = {
        "project": base / "project.yaml",
        "materials": base / files.materials,
        "components": base / files.components,
        "settings": base / files.settings if files.settings else None,
        "calibration": base / files.calibration if files.calibration else None,
    }
    for key, path in targets.items():
        if key in FILES and path is not None and path.is_file():
            if add_modeline(path, out / schema_filename(key)):
                print(f"  підказку схеми додано: {path}")
    return 0


def _airfoils(args: argparse.Namespace) -> int:
    """Підбір профілю: перебір кандидатів з повним розрахунком, таблиця за зниженням."""
    from .sizing.survey import WARNING, survey, to_json

    try:
        project = load_project(args.project)
    except ConfigError as e:
        return _report(e.issues)
    print(f"Проєкт: {project.spec.name}; поточний профіль {project.spec.wing.root_airfoil}")

    def progress(i: int, n: int, name: str) -> None:
        print(f"  профіль {i}/{n}: {name}", flush=True)

    rows = survey(project, names=args.only, timeout=args.timeout, progress=progress)
    out = Path(args.out) if args.out else project.base_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "airfoils.json", to_json(rows, project))

    cols = [("профіль", 10), ("t,%", 5), ("f,%", 4), ("зниж.", 6), ("якість", 6), ("V", 5)]
    cols += [("кут", 5), ("маса", 5), ("бал.", 5)]
    head = " ".join(f"{n:{w}}" if i == 0 else f"{n:>{w}}" for i, (n, w) in enumerate(cols))
    head += "  критерії"
    print()
    print(head)
    for r in rows:
        mark = "*" if r.current else " "
        if r.status != "ok":
            print(f"{mark}{r.airfoil:9} {r.thickness:5.1f} {r.camber:4.1f}  — {r.reason}")
            continue
        crit = "✅" if r.criteria_ok else "❌ " + ", ".join(r.failing)
        print(
            f"{mark}{r.airfoil:9} {r.thickness:5.1f} {r.camber:4.1f} {r.sink:6.3f} "
            f"{r.l_over_d:6.1f} {r.v:5.2f} {r.wing_incidence:5.1f} {r.mass:5.0f} "
            f"{r.ballast:5.1f}  {crit}"
        )
    print(f"\n* — поточний; зниження, м/с; кут установки крила, °. Попередження: {WARNING}.")
    print(f"результат: {out / 'airfoils.json'}")
    return 0


def _new(args: argparse.Namespace) -> int:
    """Новий проєкт із шаблону."""
    from .templates import TEMPLATES, NewProjectError, create_project

    if args.list:
        for t in TEMPLATES.values():
            print(f"  {t.key:10} {t.title}")
        return 0
    if not args.dir:
        print("вкажіть теку нового проєкту", file=sys.stderr)
        return 2
    try:
        path = create_project(Path(args.dir), args.template, args.name)
    except NewProjectError as e:
        print(f"Помилка: {e}", file=sys.stderr)
        return 2
    print(f"проєкт створено: {path}")
    print(f"  розрахунок: uv run avia design {path}")
    print(f"  інтерфейс:  uv run avia serve {path.parent}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    from .ui import serve

    base = Path(args.project)
    if not (base / "project.yaml").is_file() and not base.is_file():
        print(f"немає project.yaml у {base}", file=sys.stderr)
        return 2
    return serve(base, args.port, open_browser=not args.no_browser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="avia", description="Проєктування авіамоделей")
    sub = parser.add_subparsers(dest="command", required=True)
    design = sub.add_parser("design", help="розрахувати модель і згенерувати out/")
    design.add_argument("project", help="шлях до project.yaml")
    design.add_argument("--out", help="тека результатів (за замовчуванням out/ поруч з проєктом)")
    design.set_defaults(func=_design)

    rib = sub.add_parser("rib", help="одна нервюра в DXF (перевірка ланцюжка до лазера)")
    rib.add_argument("project", help="шлях до project.yaml")
    rib.add_argument("--airfoil", help="профіль (за замовчуванням кореневий)")
    rib.add_argument("--chord", type=float, help="хорда, мм (за замовчуванням коренева)")
    rib.add_argument("--twist", type=float, default=0.0, help="закрутка, градуси")
    rib.add_argument("--id", default="R00", help="ID деталі для гравіювання")
    rib.add_argument("--out", help="шлях до DXF")
    rib.set_defaults(func=_rib)

    comb = sub.add_parser("comb", help="калібрувальні гребінки для листових матеріалів")
    comb.add_argument("project", help="шлях до project.yaml")
    comb.add_argument("--material", nargs="*", help="лише ці id матеріалів")
    comb.add_argument("--out", help="тека для DXF (за замовчуванням out/comb/)")
    comb.set_defaults(func=_comb)

    polar = sub.add_parser("polar", help="поляра профілю через XFOIL")
    polar.add_argument("project", help="шлях до project.yaml")
    polar.add_argument("--airfoil", help="профіль (за замовчуванням кореневий)")
    polar.add_argument("--re", type=float, required=True, help="число Рейнольдса")
    polar.add_argument("--ncrit", type=float, help="перевизначити Ncrit із settings")
    polar.add_argument("--table", action="store_true", help="вивести всю таблицю")
    polar.set_defaults(func=_polar)

    schema = sub.add_parser("schema", help="JSON Schema для підказок і перевірки YAML у редакторі")
    schema.add_argument(
        "--project",
        help="тека проєкту: схеми в .avia/schema/ і підказка першим рядком кожного YAML",
    )
    schema.add_argument("--out", help="тека для схем (за замовчуванням schemas/)")
    schema.set_defaults(func=_schema)

    af = sub.add_parser("airfoils", help="підбір профілю: перебір кандидатів за зниженням")
    af.add_argument("project", help="шлях до project.yaml")
    af.add_argument("--only", nargs="*", help="лише ці профілі (поточний — завжди)")
    af.add_argument(
        "--timeout", type=float, default=30.0, help="найдовше очікування поляри XFOIL, с"
    )
    af.add_argument("--out", help="тека результатів (за замовчуванням out/ поруч з проєктом)")
    af.set_defaults(func=_airfoils)

    new = sub.add_parser("new", help="новий проєкт із шаблону")
    new.add_argument("dir", nargs="?", help="тека нового проєкту (не має існувати)")
    new.add_argument(
        "--template", default="xps-free", help="шаблон (за замовчуванням xps-free; --list)"
    )
    new.add_argument("--name", help="назва моделі")
    new.add_argument("--list", action="store_true", help="показати шаблони")
    new.set_defaults(func=_new)

    srv = sub.add_parser("serve", help="інтерфейс у браузері для параметрів проєкту")
    srv.add_argument("project", help="тека проєкту (або шлях до project.yaml)")
    srv.add_argument("--port", type=int, default=8770, help="порт (за замовчуванням 8770)")
    srv.add_argument("--no-browser", action="store_true", help="не відкривати браузер")
    srv.set_defaults(func=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
