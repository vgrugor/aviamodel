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
from .config import ConfigError, Issue, load_project
from .config.models import SheetMaterial
from .export.dxf import SheetLayout, write_sheet_dxf
from .geometry import build_fuselage, build_tail, build_wing
from .mass import Placement, balance, by_group, mass_items
from .mass import total as mass_total
from .nesting import place_single, stack_vertical
from .parts2d import (
    build_fuselage_parts,
    build_rib_parts,
    build_tail_parts,
    make_comb,
    make_rib,
    make_tab_sample,
)
from .structure import check_spar, propose_caps


def _report(issues: list[Issue]) -> int:
    print(f"Помилки у вхідних файлах ({len(issues)}):", file=sys.stderr)
    for issue in issues:
        print(f"  • {issue}", file=sys.stderr)
    return 2


def _design(args: argparse.Namespace) -> int:
    try:
        project = load_project(args.project)
    except ConfigError as e:
        return _report(e.issues)
    library = AirfoilLibrary.for_project(project)
    if issues := check_project_airfoils(project, library):
        return _report(issues)

    out = Path(args.out) if args.out else project.base_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    spec = project.spec
    print(f"Проєкт: {spec.name}")
    print(f"  розмах {spec.span:g} мм, панелей на половину крила: {len(spec.wing.panels)}")
    print(f"  матеріалів: {len(project.materials)}, компонентів: {len(project.components)}")

    wing = build_wing(project, library)
    ribs = build_rib_parts(project, wing)
    # кути установки поки 0 — їх визначатиме sizing (задача 13)
    fuselage = build_fuselage(project, library.get(spec.wing.root_airfoil))
    fus_parts = build_fuselage_parts(project, fuselage)
    tail = build_tail(project, fuselage)
    tail_parts = build_tail_parts(project, tail)
    margin = project.settings.nesting.sheet_margin
    warnings = list(wing.warnings) + list(fuselage.warnings) + list(tail.warnings)
    for group, parts in (("ribs", ribs), ("fuselage", fus_parts), ("tail", tail_parts)):
        for part in parts:
            warnings += part.warnings
            material = project.materials[part.material]
            assert isinstance(material, SheetMaterial)
            try:
                placed, (w, h) = place_single(part, material, spec.laser.bed, margin)
            except ValueError as e:
                warnings.append(f"{e} — потрібен стик (задачі 14–15)")
                continue
            write_sheet_dxf(
                SheetLayout(w, h, (placed,), material.laser.kerf), out / group / f"{part.id}.dxf"
            )
    total = sum(p.quantity for p in ribs)
    print(f"  нервюр: {len(ribs)} типів, {total} шт. → {out / 'ribs'}")
    total_f = sum(p.quantity for p in fus_parts)
    print(f"  фюзеляж: {len(fus_parts)} типів, {total_f} шт. → {out / 'fuselage'}")
    print(f"  оперення: {len(tail_parts)} деталей → {out / 'tail'}")
    for cs, name in ((tail.stab, "руль висоти"), (tail.fin, "руль напрямку")):
        print(
            f"    {name}: ±{cs.throw_deg:g}°, плече кабанчика {cs.horn_arm:.1f} мм, "
            f"скіс {cs.bevel:.2f} мм"
        )
    for rod in tail.pushrods:
        print(f"    тяга {rod.id}: {rod.length:.0f} мм ({rod.material})")

    items = mass_items(
        project,
        wing,
        ribs,
        fuselage,
        fus_parts,
        tail,
        tail_parts,
        Placement(0.0, float(fuselage.top(0.0))),
    )
    m0, cg0 = mass_total(items)
    groups = {
        "wing": "крило",
        "fuselage": "фюзеляж",
        "tail": "оперення",
        "components": "компоненти",
        "covering": "обтяжка",
        "glue": "клей",
    }
    print(f"  маса без баласту: {m0:.0f} г, ЦТ x = {cg0[0]:.1f} мм")
    print("    " + ", ".join(f"{groups.get(k, k)} {v:.0f} г" for k, v in by_group(items).items()))
    if args.cg is not None:
        res = balance(items, fuselage, args.cg)
        print(
            f"  балансування на x = {args.cg:g} мм: баласт {res.ballast:.0f} г, "
            f"маса {res.mass:.0f} г, ЦТ x = {res.cg[0]:.1f} мм"
        )
        for cid, x in res.positions.items():
            print(f"    {cid}: x = {x:.0f} мм")
        warnings += list(res.warnings)
        m_design = res.mass
    else:
        m_design = m0

    spar = check_spar(project, wing, m_design)
    sf = project.settings.structure.safety_factor
    print(
        f"  лонжерон {spar.material}: n = {spar.load_factor:g}, підйомна сила {spar.lift:.0f} Н, "
        f"M корінь {spar.stations[0].moment / 1000:.1f} Н·м"
    )
    verdict = "✅" if spar.ok else "❌"
    print(
        f"    {verdict} мін. запас {spar.min_margin:+.0%} "
        f"(y = {spar.min_margin_y:.0f} мм, k = {sf:g}), "
        f"перемичка нервюр {spar.min_rib_web:.1f} мм"
        + (f", стінка {spar.min_web_margin:+.0%}" if spar.min_web_margin is not None else "")
    )
    warnings += list(spar.warnings)
    if not spar.ok:
        options = propose_caps(project, wing, m_design)
        if options:
            names = ", ".join(f"{mid} ({g:.1f} г/м)" for mid, _, g in options[:3])
            print(f"    рейки, що проходять: {names}")
        else:
            print("    жодна рейка з materials не проходить — додайте міцнішу або нижчу")
    for warning in warnings:
        print(f"Попередження: {warning}", file=sys.stderr)
    print(f"Результати: {out}")
    return 0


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
    if sheets and not failed:
        print(
            "Підберіть паз з найкращою посадкою: його підпис — fit_clearance. "
            "Виміряйте ширину шипа-зразка (номінал 10.00): kerf += 10.00 − виміряне."
        )
    return 1 if failed else 0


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="avia", description="Проєктування авіамоделей")
    sub = parser.add_subparsers(dest="command", required=True)
    design = sub.add_parser("design", help="розрахувати модель і згенерувати out/")
    design.add_argument("project", help="шлях до project.yaml")
    design.add_argument("--out", help="тека результатів (за замовчуванням out/ поруч з проєктом)")
    design.add_argument(
        "--cg", type=float, help="цільовий ЦТ x, мм (поки вручну; далі його дасть sizing)"
    )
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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
