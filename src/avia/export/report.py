"""``report.html``: усі розрахунки, критерії, маса, міцність, виробництво й попередження.

Звіт генерується завжди — і коли критерії не виконано: тоді він починається з
переліку проблем і порад. Один файл без зовнішніх залежностей (стилі вбудовані,
графіки — inline SVG), посилання на DXF, ``bom.csv`` і ``viewer.html`` відносні.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..calibration import CalibrationReport
from ..export.bom import CutItem
from ..mass import by_group
from ..mass.balance import LEAD_G_PER_MM3, PLASTICINE_G_PER_MM3
from ..model3d import Collision
from ..nesting.layout import Sheet
from ..sizing import SizingResult

GROUPS = {
    "wing": "Крило",
    "fuselage": "Фюзеляж",
    "tail": "Оперення",
    "components": "Компоненти",
    "covering": "Обтяжка",
    "glue": "Клей",
    "ballast": "Баласт",
}


@dataclass(frozen=True)
class ReportData:
    result: SizingResult
    sheets: list[Sheet]
    stock_plan: dict[str, list[list[str]]]
    cut_items: list[CutItem]
    collisions: list[Collision]
    step_titles: dict[int, str]
    warnings: list[str]
    n_split: int
    calibration: CalibrationReport | None = None
    dowels: tuple = ()
    """Перевірка паличок під гумки крила (``structure.dowels.DowelCheck``)."""
    keys: tuple = ()
    """Перевірка ключів стику панелей (``structure.joint_keys.KeyCheck``)."""


def _free_flight_card(r: SizingResult) -> str:
    """Картка «Вільний політ»: ніс, баласт і налаштування в полі."""
    bal = r.state.balance
    lines = []
    if r.nose is not None:
        lines.append(
            f"Ніс підібрано: <b>{r.nose.length:.0f} мм</b> від ПК крила "
            f"(у project.yaml {r.nose.original:.0f} мм)."
        )
    if bal.ballast:
        lead = bal.ballast / (LEAD_G_PER_MM3 * 1e3)
        clay = bal.ballast / (PLASTICINE_G_PER_MM3 * 1e3)
        lines.append(
            f"Баласт <b>{bal.ballast:.1f} г</b> у носовому відсіку: свинець ≈ {lead:.1f} см³ "
            f"або пластилін ≈ {clay:.0f} см³. Закріпіть, щоб не зсувався при посадці."
        )
    steps = [
        f"Доважте баласт так, щоб модель висіла горизонтально на пальцях у мітці ЦТ "
        f"(<b>{bal.cg[0]:.0f} мм</b> від ПК кореня). Розрахунок лишає запас "
        f"≈ {r.project.settings.free_flight.trim_ballast:g} г, щоб підігнати в обидва боки.",
        "Пробні запуски над високою травою: плавно, рівно, носом трохи вниз, з невеликою швидкістю.",
        "Пікірує круто — зніміть трохи баласту; «клює» й гойдається (кабрування, звалювання) — "
        "додайте баласт по 0.5–1 г.",
        "Коло: підігніть задню кромку кіля на 1–2 мм у бік повороту (теплом від долоні або "
        "надрізом зі скотчем). Велике коло тримає модель поруч і не дає піти в спіраль.",
        "Таймера немає — у сильний термік не запускайте: модель може відлетіти.",
    ]
    return (
        '<div class="card"><b>Вільний політ (без керування)</b>'
        + "".join(f"<p>{t}</p>" for t in lines)
        + "<ol>"
        + "".join(f"<li>{t}</li>" for t in steps)
        + "</ol></div>"
    )


def e(v: object) -> str:
    return html.escape(str(v))


def _num(v: float, digits: int = 1) -> str:
    return f"{v:,.{digits}f}".replace(",", " ")


CSS = """
:root { --bg:#f6f4ef; --card:#fff; --ink:#1d1d1b; --muted:#6b6860; --line:#e2ddd2;
  --ok:#2e7d4f; --bad:#c0392b; --accent:#2f6db5; --bar:#c9a978; }
@media (prefers-color-scheme: dark) { :root { --bg:#1b1c1e; --card:#242629; --ink:#e9e7e2;
  --muted:#a29f97; --line:#383a3e; --ok:#5cc58a; --bad:#ec6b5e; --accent:#6fa4e8; --bar:#a8875a; } }
* { box-sizing:border-box } body { margin:0; background:var(--bg); color:var(--ink);
  font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif }
main { max-width:1040px; margin:0 auto; padding:28px 20px 60px }
h1 { font-size:26px; margin:0 } h2 { font-size:18px; margin:28px 0 10px }
.sub { color:var(--muted) } .card { background:var(--card); border:1px solid var(--line);
  border-radius:10px; padding:14px 18px; margin:10px 0 }
.verdict { font-size:16px; font-weight:600 } .ok { color:var(--ok) } .bad { color:var(--bad) }
table { border-collapse:collapse; width:100% } th,td { text-align:left; padding:5px 8px;
  border-bottom:1px solid var(--line); vertical-align:top } th { color:var(--muted); font-weight:500 }
td.n { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:10px }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 14px }
.kpi b { display:block; font-size:22px; font-variant-numeric:tabular-nums } .kpi span { color:var(--muted) }
.bar { height:10px; background:var(--bar); border-radius:3px }
td:has(> .bar) { width:45% } a { color:var(--accent) }
ul.warn li { margin:3px 0 } svg text { fill:var(--muted); font-size:11px }
nav a { margin-right:12px } code { font-size:12px }
"""


def _kpi(value: str, label: str) -> str:
    return f'<div class="kpi"><b>{value}</b><span>{e(label)}</span></div>'


def _bend_note(project, wing) -> str:  # noqa: ANN001
    """Як розгортка враховує згин обшивки і як уточнити глибину за пробним згином."""
    from ..parts2d.bend_kit import side_per_mm, test_station
    from ..parts2d.wrap_skin import neutral_depths

    t = project.materials[project.spec.wing.materials.skin].thickness.measured
    d_lo, d_up = neutral_depths(project)
    st = test_station(project, wing)
    k_lo, k_up = side_per_mm(project, wing, st, d_lo, d_up) if st else (0.0, 0.0)
    depth = f"{d_lo:g}" if d_lo == d_up else f"{d_lo:g} (низ) і {d_up:g} (верх)"
    return (
        f"<li>Розгортка враховує згин: лист зберігає довжину на глибині "
        f"{depth} × {t:g} мм від зовнішньої поверхні — окремо від лінії згину для нижньої й "
        "верхньої половини (<code>foam.skin_neutral_depth</code>, <code>_lower</code>, "
        "<code>_upper</code>). Перевірте до різання обшивки: пробний набір "
        "згину — <code>avia comb</code> (кнопка гребінок в інтерфейсі) → "
        "<code>out/comb/bend-frame-*.dxf</code> (дві нервюри й шматок стінки) і "
        "<code>bend-skin-*.dxf</code> (смужка обшивки на них). Зібрати як крило: "
        "стінку — на нижню половину смужки, нервюри — у прорізи стінки й нижні пази; скотч — як "
        "на обшивці; "
        "загнути по носку. Лінійкою: на скільки лінія згину лягла за носок на верхню поверхню "
        "(<code>fold_offset</code>, на нижню — мінус) і на скільки верхній кінець виходить за "
        "нижній (<code>delta</code>, не доходить — мінус) — у "
        "<code>calibration.yaml → bend_tests</code>. 1 мм зміщує глибину низу на "
        f"{k_lo:.3f}, верху — на {k_up:.3f}.</li>"
    )


def _locator_note(asm) -> str:  # noqa: ANN001
    """Фіксатор крила W-LOC (wing-locator/02): розміри й шпангоути, у які він упирається."""
    from ..geometry import FormerKind
    from ..parts2d.fuselage import LOCATOR_ID

    part = next((q for q in asm.fuselage_parts if q.id == LOCATOR_ID), None)
    if part is None:
        return ""
    fg = asm.fuselage
    le = next(f.id for f in fg.formers if f.kind is FormerKind.wing_le)
    te = next(f.id for f in fg.formers if f.kind is FormerKind.wing_te)
    minx, miny, maxx, maxy = part.outline.bounds
    t = asm.project.materials[part.material].thickness.measured
    return (
        f"<li><b>Фіксатор крила {LOCATOR_ID}</b> ({maxx - minx:.0f} × {maxy - miny:.0f} мм, "
        f"{t:g} мм): покладіть зібране крило на ложемент, підсуньте пластину знизу між "
        f"бортами — торцями вона упирається в шпангоути {le} і {te} — і приклейте до нижньої "
        "поверхні крила по кореневому стику (пластина згинається по профілю). Тепер крило "
        "стає на фюзеляж лише в одному положенні й не зсувається вперед-назад і вбік.</li>"
    )


def _assembly_order(wing) -> str:  # noqa: ANN001
    """Порядок склеювання модулів і висота кінця крила (modular-wing/04)."""
    from ..parts2d.joint_lift import joint_lifts

    lifts = joint_lifts(wing)
    out = (
        "<li><b>Склеювання модулів</b> (кожен модуль спершу зібраний і обклеєний окремо): "
        "<ol><li>намастіть ключ стику й кишені — ключ вклеюється в кишені <b>обох</b> модулів "
        "одночасно; на ключі зламу плече <b>IN</b> — у модуль ближче до кореня, <b>OUT</b> — "
        "у крайній (два шари ключа склейте мітками в один бік, щоб одні лишились видимі);"
        "</li><li>склейте торці обшивки й торцеві нервюри (клин між нервюрами "
        "заповнить клей);</li><li>поки клей не схопився — перевірте висоту кінця крила (нижче);"
        "</li><li>після висихання — скотч через стик зверху й знизу.</li></ol></li>"
    )
    if lifts:
        out += (
            "<li>Висота кінця: внутрішня частина лежить нижньою поверхнею на столі (хорди "
            "горизонтально), від столу до нижньої поверхні кінцевої нервюри піднятої частини:"
            "<ul>"
            + "".join(
                f"<li>стик {j.joint} (ключ {j.key}, кут {j.angle:g}°): лежить {j.lying}, "
                f"піднята {j.raised} — передня кромка <b>{j.le:.0f} мм</b>, задня "
                f"<b>{j.te:.0f} мм</b></li>"
                for j in lifts
            )
            + "</ul></li>"
        )
    return out


def _table(head: list[str], rows: list[list[str]], numeric: set[int] = frozenset()) -> str:
    th = "".join(
        f"<th{' style=text-align:right' if i in numeric else ''}>{e(h)}</th>"
        for i, h in enumerate(head)
    )
    body = "".join(
        "<tr>"
        + "".join(f"<td{' class=n' if i in numeric else ''}>{c}</td>" for i, c in enumerate(r))
        + "</tr>"
        for r in rows
    )
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _stress_chart(ys: list[float], stress: list[float], allow: float) -> str:
    """Напруження в полиці по розмаху й допустиме (σ_доп / k) — inline SVG."""
    w, h, pad = 640, 190, 40
    top = max(max(stress), allow) * 1.15 or 1.0
    x0, x1 = min(ys), max(ys)

    def px(y: float) -> float:
        return pad + (y - x0) / (x1 - x0 or 1) * (w - 2 * pad)

    def py(v: float) -> float:
        return h - pad - v / top * (h - 2 * pad)

    pts = " ".join(f"{px(y):.1f},{py(v):.1f}" for y, v in zip(ys, stress, strict=True))
    ya = py(allow)
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Напруження в полиці по розмаху">'
        f'<line x1="{pad}" x2="{w - pad}" y1="{h - pad}" y2="{h - pad}" stroke="var(--line)"/>'
        f'<line x1="{pad}" x2="{w - pad}" y1="{ya:.1f}" y2="{ya:.1f}" stroke="var(--bad)" stroke-dasharray="5 4"/>'
        f'<text x="{w - pad}" y="{ya - 5:.1f}" text-anchor="end">допустиме {allow:.0f} МПа (з коефіцієнтом безпеки)</text>'
        f'<polyline points="{pts}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>'
        f'<text x="{px(ys[0]) + 6:.1f}" y="{py(stress[0]) - 6:.1f}">σ корінь {stress[0]:.0f} МПа</text>'
        f'<text x="{pad}" y="{h - 12}">y = {x0:.0f} мм (корінь)</text>'
        f'<text x="{w - pad}" y="{h - 12}" text-anchor="end">{x1:.0f} мм (законцівка)</text></svg>'
    )


def write_report(out: Path, data: ReportData) -> Path:
    r = data.result
    st = r.state
    a = st.aero
    asm = st.assembly
    spec = r.project.spec
    bal = st.balance
    fg = asm.fuselage
    ok = r.ok and not data.collisions
    parts: list[str] = []
    add = parts.append

    add(f"<h1>{e(spec.name)}</h1>")
    add(
        f'<div class="sub">Звіт Avia · {date.today().isoformat()} · розмах {_num(spec.span, 0)} мм</div>'
    )
    add(
        '<nav class="sub" style="margin-top:6px">'
        '<a href="#criteria">Критерії</a><a href="#flight">Політ</a><a href="#mass">Маса</a>'
        '<a href="#strength">Міцність</a><a href="#geometry">Геометрія</a><a href="#production">Виробництво</a>'
        '<a href="#iterations">Ітерації</a><a href="#warnings">Попередження</a></nav>'
    )
    if ok:
        add(
            '<div class="card verdict ok">✅ Модель проходить усі критерії «полетить», колізій немає.</div>'
        )
    else:
        problems = [c.title for c in r.criteria if not c.ok]
        if data.collisions:
            problems.append(f"колізії ({len(data.collisions)})")
        if not st.converged:
            problems.append("ітерації не зійшлися")
        add(f'<div class="card verdict bad">❌ Не виконано: {e(", ".join(problems))}.</div>')
        if r.suggestions:
            add(
                '<div class="card"><b>Поради</b><ul>'
                + "".join(f"<li>{e(s)}</li>" for s in r.suggestions)
                + "</ul></div>"
            )

    add('<div class="grid">')
    add(_kpi(f"{_num(bal.mass, 0)} г", "маса з баластом"))
    add(_kpi(f"{_num(bal.cg[0], 1)} мм", "ЦТ від ПК кореня крила"))
    add(_kpi(f"{_num(bal.cg[0] - fg.x_nose, 0)} мм", "ЦТ від носа фюзеляжу"))
    add(_kpi(f"{a.v_design:.1f} м/с", "швидкість (мін. зниження)"))
    add(_kpi(f"{a.sink_design:.2f} м/с", "зниження"))
    add(_kpi(f"{a.l_over_d:.1f}", "якість L/D"))
    add("</div>")

    # ---- критерії
    add('<h2 id="criteria">Критерії «полетить»</h2>')
    rows = []
    for c in r.criteria:
        mark = '<span class="ok">✅</span>' if c.ok else '<span class="bad">❌</span>'
        if c.key == "spar":
            value, norm = ("проходить" if c.ok else "не проходить"), ""
        elif c.key in ("static_margin", "ballast_fraction"):
            lo, hi = c.range.min, c.range.max
            value = f"{c.value:.1%}"
            if lo is not None and hi is not None:
                norm = f"{lo:.0%}…{hi:.0%}"
            else:
                norm = f"≥ {lo:.0%}" if lo is not None else f"≤ {hi:.0%}"
            norm += " САХ" if c.key == "static_margin" else ""
        else:
            value, norm = f"{c.value:.3g}", f"{e(c.describe_range())} {e(c.unit)}"
        rows.append([mark, e(c.title), value, norm])
    add(_table(["", "Критерій", "Значення", "Норма"], rows, {2}))

    if r.changes:
        add("<h2>Автокорекція</h2>")
        add(
            _table(
                ["Параметр", "Було", "Стало", "Причина"],
                [[e(c.parameter), _num(c.before), _num(c.after), e(c.reason)] for c in r.changes],
                {1, 2},
            )
        )

    # ---- політ
    add('<h2 id="flight">Розрахунковий режим і балансування</h2>')
    add(
        _table(
            ["Величина", "Значення"],
            [
                ["Розрахунковий CL (мін. зниження, ≤ cl_margin·CLmax)", f"{a.cl_design:.2f}"],
                ["CLmax крила / кут зриву", f"{a.cl_max_wing:.2f} / {a.alpha_stall_deg:.1f}°"],
                ["Швидкість зриву", f"{a.v_stall:.1f} м/с"],
                ["Re кореневої хорди", _num(a.re_root_design, 0)],
                ["Кут установки крила (фюзеляж по потоку)", f"{asm.wing_incidence_deg:.1f}°"],
                ["Кут установки стабілізатора", f"{asm.stab_incidence_deg:.1f}°"],
                ["Декаланж", f"{a.decalage_deg:.1f}°"],
                ["Нейтральна точка (з поправками)", f"{_num(st.x_np)} мм від ПК кореня"],
                [
                    "Центр тяжіння",
                    f"<b>{_num(bal.cg[0])} мм від ПК кореня</b> ({_num(bal.cg[0] - fg.x_nose, 0)} мм від носа)",
                ],
                ["Статичний запас", f"{st.static_margin:.1%} САХ ({_num(a.wing.mac, 0)} мм)"],
                ["Скіс потоку dε/dα", f"{a.downwash_gradient:.2f}"],
                ["Ефективний поліедр", f"{a.dihedral_effective_deg:.1f}°"],
            ],
            {1},
        )
    )
    add(
        '<p class="sub">Мітка ЦТ: відміряйте від передньої кромки кореня крила назад і позначте на нижній поверхні; '
        "модель на пальцях у цій точці має висіти горизонтально.</p>"
    )

    if spec.free_flight:
        add(_free_flight_card(r))

    # ---- маса
    add('<h2 id="mass">Маса</h2>')
    groups = by_group(list(bal.items))
    total = sum(groups.values())
    rows = []
    for k, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        bar = f'<div class="bar" style="width:{100 * v / total:.1f}%;min-width:2px"></div>'
        rows.append([e(GROUPS.get(k, k)), _num(v), f"{v / total:.0%}", bar])
    add(_table(["Група", "г", "%", ""], rows, {1, 2}))
    if bal.positions or bal.ballast:
        pos = [[e(cid), f"{_num(x, 0)} мм"] for cid, x in bal.positions.items()]
        if bal.ballast:
            ballast = next(i for i in bal.items if i.id == "BALLAST")
            pos.append([f"Баласт {_num(bal.ballast)} г", f"{_num(ballast.cg[0], 0)} мм"])
        add(
            "<p><b>Положення компонентів (X від ПК кореня)</b></p>"
            + _table(["Компонент", "X"], pos, {1})
        )
    heavy = sorted(bal.items, key=lambda i: -i.mass)[:15]
    add(
        "<details><summary>Найважчі елементи</summary>"
        + _table(
            ["Елемент", "Група", "г", "X ЦТ, мм", ""],
            [
                [
                    e(i.id),
                    e(GROUPS.get(i.group, i.group)),
                    _num(i.mass),
                    _num(i.cg[0], 0),
                    "оцінка" if i.estimate else "",
                ]
                for i in heavy
            ],
            {2, 3},
        )
        + "</details>"
    )

    # ---- міцність
    sp = st.spar
    add('<h2 id="strength">Міцність лонжерона</h2>')
    verdict = '<span class="ok">✅</span>' if sp.ok else '<span class="bad">❌</span>'
    if sp.approx:
        add(
            f"<p>{verdict} Крило «{e(sp.material)}» як коробка: обшивка + скотч + стінка. "
            f"Перевантаження n = {sp.load_factor:g}, підйомна сила {_num(sp.lift)} Н, "
            f"коефіцієнт безпеки {r.project.settings.structure.safety_factor:g}. "
            f"Мінімальний запас <b>{sp.min_margin:+.0%}</b> на y = {sp.min_margin_y:.0f} мм"
            + (
                f"; стінка на зсув {sp.min_web_margin:+.0%}"
                if sp.min_web_margin is not None
                else ""
            )
            + f'.</p><p class="sub">⚠️ {e(sp.note)}.</p>'
        )
    else:
        add(
            f"<p>{verdict} Полиці <code>{e(sp.material)}</code>, перевантаження n = {sp.load_factor:g}, "
            f"підйомна сила {_num(sp.lift)} Н, коефіцієнт безпеки {r.project.settings.structure.safety_factor:g}. "
            f"Мінімальний запас <b>{sp.min_margin:+.0%}</b> на y = {sp.min_margin_y:.0f} мм; "
            f"перемичка нервюр між пазами {sp.min_rib_web:.1f} мм"
            + (f"; стінка {sp.min_web_margin:+.0%}" if sp.min_web_margin is not None else "")
            + ".</p>"
        )
    cap = r.project.materials.get(sp.material)
    strength = (
        None
        if cap is None
        else r.project.settings.structure.compressive_strength.get(cap.kind.value)
    )
    if strength and len(sp.stations) > 1:
        allow = strength / r.project.settings.structure.safety_factor
        add(_stress_chart([s.y for s in sp.stations], [s.stress for s in sp.stations], allow))
    add(
        "<details><summary>По станціях</summary>"
        + _table(
            ["y, мм", "V, Н", "M, Н·м", "σ, МПа", "запас", "τ стінки, МПа"],
            [
                [
                    _num(s.y, 0),
                    _num(s.shear, 2),
                    _num(s.moment / 1000, 2),
                    _num(s.stress, 1),
                    f"{s.margin:+.0%}",
                    "" if s.web_shear is None else _num(s.web_shear, 2),
                ]
                for s in sp.stations
            ],
            {0, 1, 2, 3, 4, 5},
        )
        + "</details>"
    )

    # ---- ключі стику панелей (modular-wing)
    if data.keys:

        def _m(x: float) -> str:
            return f'<span class="{"ok" if x >= 0 else "bad"}">{x:+.0%}</span>'

        add("<h3>Стики панелей (ключі)</h3>")
        add(
            '<p class="sub">Переріз стику — обшивка зі скотчем через стик і ключ замість стінки; '
            "зминання кишені — консервативно, ніби весь момент тримає ключ. Наближено, як і "
            "перевірка лонжерона.</p>"
            + _table(
                [
                    "ключ",
                    "y, мм",
                    "M, Н·мм",
                    "ключ, мм",
                    "згин стику",
                    "зсув ключа",
                    "зминання кишені",
                ],
                [
                    [
                        e(c.key),
                        _num(c.y, 0),
                        _num(c.moment, 0),
                        f"{c.thickness:g} × {c.height:.1f}",
                        _m(c.margin_bend),
                        _m(c.margin_shear),
                        _m(c.margin_bearing),
                    ]
                    for c in data.keys
                ],
                {1, 2},
            )
        )

    # ---- палички під гумки крила
    if data.dowels:
        fs = r.project.settings.fuselage
        add("<h3>Кріплення крила гумками</h3>")
        add(
            f'<p class="sub">Натяг гумок {fs.band_tension:g} Н на паличку, порівну на два борти, '
            f"коефіцієнт безпеки {r.project.settings.structure.safety_factor:g}. Наближена оцінка "
            "(довідкові міцності; скотч не враховано — це запас).</p>"
        )
        add(
            _table(
                ["X, мм", "Шари", "До краю, мм", "Сила на борт, Н", "Зминання", "Виривання"],
                [
                    [
                        _num(c.x, 0),
                        e(" + ".join(f"{mid} {t:g}" for mid, t in c.layers)),
                        _num(c.edge),
                        _num(c.force),
                        f'<span class="{"ok" if c.margin_bearing >= 0 else "bad"}">'
                        f"{c.bearing:.1f} Н ({c.margin_bearing:+.0%})</span>",
                        f'<span class="{"ok" if c.margin_tearout >= 0 else "bad"}">'
                        f"{c.tearout:.1f} Н ({c.margin_tearout:+.0%})</span>",
                    ]
                    for c in data.dowels
                ],
                {0, 2, 3},
            )
        )
        if r.project.materials[spec.fuselage.materials.side].kind.value == "foam":
            add(
                '<p class="sub">Біля кожного отвору наклейте ззовні на борт смугу скотчу вздовж '
                "фюзеляжу (~60 мм) через отвір і проколіть отвір — скотч не дасть паличці "
                "вирвати піну до краю.</p>"
            )

    # ---- геометрія
    add('<h2 id="geometry">Геометрія</h2>')
    if spec.wing.construction.value == "foam_wrap":
        from ..parts2d.foam_ribs import joint_setback
        from ..parts2d.wrap_skin import bevel_lengths

        fs = r.project.settings.foam
        bev = max(bevel_lengths(r.project, st)[1] for st in asm.wing.stations)
        add(
            '<div class="card"><b>Крило з XPS (foam_wrap)</b><ul>'
            "<li>Лист кладіть на лазер <b>стороною зі скотчем донизу</b>: гравіювання (лінія згину "
            "по носку, лінія скосу, написи) — на внутрішньому боці.</li>"
            "<li>Обгортальна обшивка W*-SKIN: права й ліва — дзеркальні окремі деталі, не перевертайте.</li>"
            + _bend_note(r.project, asm.wing)
            + "<li>Біля ЗК сточіть на клин <b>і нижню, і верхню</b> частини обшивки — з "
            "внутрішнього боку, від гравійованих ліній скосу до краю (≈ "
            f"{bev:.0f} мм; там профіль тонший за дві обшивки), і склейте їх між собою: ЗК "
            "гостра, як у профілю.</li>"
            "<li>Крило збирається <b>модулями</b> — кожна панель кожної половини окремо (W1-R, W1-L, …): "
            "спершу стінку лонжерона W*-WEB-* (проріз зверху) — виступами в пази низу обшивки, "
            "потім нервюри (проріз знизу) згори — одночасно в прорізи стінки й пази обшивки; далі "
            "згин по носку й верх. "
            + (
                f"Біля стиків (корінь, злам) стінка закінчується за {fs.key_length:g} мм від площини "
                "стику — там кишеня під ключ стику; торцеві нервюри — без прорізу, по одній на модуль. "
                if fs.key_length > 0
                else "Торцеві нервюри — по одній на модуль. "
            )
            + "Якщо стінка модуля з кількох частин — стики за мітками J.</li>"
            + "".join(
                f"<li>Торцеві нервюри {st.id} ({'корінь' if st.kind.value == 'root' else 'злам'}) "
                "перпендикулярні своїм панелям і відступають від площини стику на "
                f"<b>{sb:.1f} мм</b>: між ними клин, його заповнює клей — сточувати не треба.</li>"
                for st in asm.wing.stations
                if (sb := joint_setback(r.project, asm.wing, st)) > 0
            )
            + _assembly_order(asm.wing)
            + _locator_note(asm)
            + (
                f"<li>Проміжні нервюри мають виступи {fs.rib_tab_length:g} мм "
                + ("зверху й знизу" if fs.upper_tabs else "лише знизу")
                + " — обшивка надягається на них наскрізними пазами (виступи урівень з "
                "поверхнею); так обшивка стає на місце без розмітки."
                + (
                    ""
                    if fs.upper_tabs
                    else " Верхня половина лягає на нервюри без пазів: притисніть її скотчем "
                    "до нервюр, зайве біля ЗК зріжте під час сточування скосу."
                )
                + " На нижній половині розгортки "
                "гравійовано <b>BOTTOM</b> (її кладуть першою), біля країв — <b>IN</b> (до "
                "кореня панелі) і <b>OUT</b> (до законцівки)."
                + (
                    f" Нижній виступ коротший на {fs.rib_tab_lower_shorter:g} мм — так низ "
                    "нервюри не сплутати з верхом."
                    if fs.rib_tab_lower_shorter > 0 and fs.upper_tabs
                    else ""
                )
                + "</li>"
                if fs.rib_tab_length > 0
                else ""
            )
            + (
                f"<li>Стінка лонжерона має виступи {fs.spar_tab_length:g} мм "
                + ("зверху й знизу" if fs.upper_tabs else "знизу")
                + " посередині кількох прольотів — вони заходять у пази обшивки на лінії "
                "лонжерона й показують, куди клеїться стінка."
                + (
                    f" Нижні виступи коротші на {fs.spar_tab_lower_shorter:g} мм — так низ "
                    "стінки не сплутати з верхом."
                    if fs.spar_tab_lower_shorter > 0 and fs.upper_tabs
                    else ""
                )
                + " Кінці кожного шматка стінки позначені: <b>IN</b> — до кореня, <b>OUT</b> — "
                "до законцівки." + "</li>"
                if fs.spar_tab_length > 0
                else ""
            )
            + "<li>Стики обшивки на корені й зламі заклейте скотчем зверху й знизу.</li>"
            "<li>Закрутки й стапельних ніжок немає.</li></ul></div>"
        )
    if r.project.materials[spec.fuselage.materials.side].kind.value == "foam":
        add(
            '<div class="card"><b>Фюзеляж з XPS</b><ul>'
            "<li>Лист кладіть на лазер <b>стороною зі скотчем донизу</b>: написи — на "
            "внутрішньому боці, скотч — ззовні.</li>"
            "<li>Борти дзеркальні: F-SIDE…-R — <b>правий</b>, F-SIDE…-L — <b>лівий</b>. Не "
            "перевертайте й не міняйте місцями — інакше скотч опиниться всередині.</li>"
            "<li>Днище F-BOTTOM — написом всередину фюзеляжу; палубу F-DECK і люк F-HATCH "
            "переверніть написом донизу, всередину. Дублери F-DBL клеяться на борти "
            "зсередини будь-яким боком.</li>"
            "<li>Якщо борт чи днище розрізані (.1 — передня частина, .2 — наступна…), склейте "
            "частини встик по порядку: стик борту лягає під дублер, стик днища — під "
            "шпангоут.</li></ul></div>"
        )
    add(
        _table(
            ["Величина", "Значення"],
            [
                ["Площа крила", f"{_num(a.wing.area / 1e4)} дм²"],
                ["Подовження", f"{a.wing.aspect_ratio:.1f}"],
                ["САХ", f"{_num(a.wing.mac)} мм"],
                ["Площа стабілізатора", f"{_num(a.htail.area / 1e4)} дм²"],
                ["Vh / Vv", f"{a.vh:.3f} / {a.vv:.4f}"],
                ["Навантаження на крило", f"{a.wing_loading:.1f} г/дм²"],
            ],
            {1},
        )
    )
    add(
        _table(
            ["Панель", "Довжина", "Хорда кінця", "V", "Закрутка", "Профіль кінця"],
            [
                [
                    str(i + 1),
                    _num(p.length, 0),
                    _num(p.tip_chord, 0),
                    f"{p.dihedral_deg:g}°",
                    f"{p.twist_deg:g}°",
                    e(p.tip_airfoil or "—"),
                ]
                for i, p in enumerate(spec.wing.panels)
            ],
            {1, 2, 3, 4},
        )
    )
    s, f = spec.tail.stabilizer, spec.tail.fin
    add(
        _table(
            ["Поверхня", "X ПК", "Корінь", "Кінець", "Розмах/висота"],
            [
                [
                    "Стабілізатор",
                    _num(s.x_le, 0),
                    _num(s.root_chord, 0),
                    _num(s.tip_chord, 0),
                    _num(s.span, 0),
                ],
                [
                    "Кіль",
                    _num(f.x_le, 0),
                    _num(f.root_chord, 0),
                    _num(f.tip_chord, 0),
                    _num(f.span, 0),
                ],
            ],
            {1, 2, 3, 4},
        )
    )
    rods = ", ".join(f"{e(p.id)} {p.length:.0f} мм" for p in asm.tail.pushrods)
    tg = asm.tail
    if not tg.controlled:
        horns = ""
    elif tg.stab.horn_hole is not None:
        horns = (
            f"Покупні кабанчики: тягу руля висоти — в отвір <b>{tg.stab.horn_hole:g} мм</b> "
            f"(±{tg.stab.horn_throw:.0f}°, потрібно ±{tg.stab.throw_deg:g}°), руля напрямку — в отвір "
            f"<b>{tg.fin.horn_hole:g} мм</b> (±{tg.fin.horn_throw:.0f}°, потрібно ±{tg.fin.throw_deg:g}°). "
            "Зайвий хід зріжте кінцевими точками на апаратурі."
        )
    else:
        horns = (
            f"Плече кабанчика: руль висоти {tg.stab.horn_arm:.1f} мм, "
            f"руль напрямку {tg.fin.horn_arm:.1f} мм."
        )
    if tg.controlled:
        add(f'<p class="sub">Тяги: {rods}. {horns}</p>')

    # ---- виробництво
    add('<h2 id="production">Виробництво</h2>')
    n_parts = sum(p.quantity for p in asm.parts())
    add(
        f"<p>Деталей: {len(asm.parts())} типів, {n_parts} шт.; розрізано зі стиками: {data.n_split}. "
        f'Специфікація — <a href="bom.csv">bom.csv</a>, 3D — <a href="viewer.html">viewer.html</a>.</p>'
    )
    from ..nesting.groups import group_order, group_title

    def sheet_rows(sheets) -> list[list[str]]:  # noqa: ANN001
        rows = []
        for sh in sheets:
            zone = f"зона {sh.segment} (від {sh.offset:.0f} мм)" if sh.segment else "весь лист"
            bw, bh = sh.blank
            ids = sorted({p.id for p in sh.parts})
            rows.append(
                [
                    f'<a href="sheets/{e(sh.name)}.dxf">{e(sh.name)}</a>',
                    e(sh.material),
                    zone,
                    str(len(sh.parts)),
                    f"{bw:.0f} × {bh:.0f}",
                    f"{sh.utilization:.0%}",
                    e(", ".join(ids)),
                ]
            )
        return rows

    head = ["DXF", "Матеріал", "Зона", "Деталей", "Заготовка, мм", "Заповнення", "Деталі"]
    groups = sorted({sh.group for sh in data.sheets}, key=group_order)
    if groups == [""]:
        add(_table(head, sheet_rows(data.sheets), {3, 5}))
    else:
        add(
            '<p class="sub">Розкладка за групами складання: кожна група — на власних листах; '
            "заготовка — найменший прямокутник з розкладкою (щоб підібрати обрізок).</p>"
        )
        for g in groups:
            own = [sh for sh in data.sheets if sh.group == g]
            per_mat = {}
            for sh in own:
                per_mat.setdefault(sh.material, set()).add(sh.index)
            totals = ", ".join(f"{e(m)} — {len(i)} лист." for m, i in sorted(per_mat.items()))
            add(f'<h3>{e(g)} — {e(group_title(g))}</h3><p class="sub">{totals}</p>')
            add(_table(head, sheet_rows(own), {3, 5}))
    add(
        "<p><b>Рейки й прутки (cut-list)</b></p>"
        + _table(
            ["Позиція", "Матеріал", "Довжина, мм", "Шт."],
            [[e(i.id), e(i.material), _num(i.length, 0), str(i.quantity)] for i in data.cut_items],
            {2, 3},
        )
    )
    add(
        _table(
            ["Заготовка", "Шт.", "Розкрій"],
            [
                [e(m), str(len(b)), "<br>".join(e(", ".join(x)) for x in b)]
                for m, b in sorted(data.stock_plan.items())
            ],
            {1},
        )
    )

    # ---- 3D і колізії
    add("<h2>Збирання й колізії</h2>")
    add("<ol>" + "".join(f"<li>{e(t)}</li>" for _, t in sorted(data.step_titles.items())) + "</ol>")
    if data.collisions:
        add(
            '<p class="bad">❌ Колізії (проникнення понад допуск):</p>'
            + _table(
                ["Деталь", "Деталь", "Глибина, мм", "Об'єм, мм³"],
                [[e(c.a), e(c.b), f"{c.depth:.2f}", _num(c.volume)] for c in data.collisions],
                {2, 3},
            )
        )
    else:
        add('<p class="ok">✅ Колізій немає.</p>')

    # ---- калібрування
    cal = data.calibration
    if cal is not None and (cal.comparisons or cal.adjustments):
        add('<h2 id="calibration">Калібрування</h2>')
        add(
            '<p class="sub">Прогноз — модель до калібрування; похибка = (прогноз − факт) / факт. '
            "Розрахунок вище вже з уточненими коефіцієнтами.</p>"
        )
        add(
            _table(
                ["Що", "Прогноз", "Факт", "Похибка"],
                [
                    [
                        e(c.item),
                        f"{_num(c.predicted, 2)} {e(c.unit)}",
                        f"{_num(c.measured, 2)} {e(c.unit)}",
                        f"{c.error:+.1%}",
                    ]
                    for c in cal.comparisons
                ],
                {1, 2, 3},
            )
        )
        if cal.adjustments:
            add(
                _table(
                    ["Коефіцієнт", "Було", "Стало", "Джерело"],
                    [
                        [e(a.parameter), f"{a.before:.4g}", f"{a.after:.4g}", e(a.source)]
                        for a in cal.adjustments
                    ],
                    {1, 2},
                )
            )
        if cal.notes:
            add('<ul class="warn">' + "".join(f"<li>{e(n)}</li>" for n in cal.notes) + "</ul>")

    # ---- ітерації
    add('<h2 id="iterations">Ітерації</h2>')
    add(
        _table(
            [
                "Раунд",
                "Крок",
                "Маса, г",
                "V, м/с",
                "NP, мм",
                "ЦТ, мм",
                "Баласт, г",
                "i крила",
                "i стаб.",
            ],
            [
                [
                    str(i.round),
                    str(i.step),
                    _num(i.mass),
                    f"{i.v:.2f}",
                    _num(i.x_np),
                    _num(i.x_cg),
                    _num(i.ballast),
                    f"{i.wing_incidence:.2f}°",
                    f"{i.stab_incidence:.2f}°",
                ]
                for i in r.iterations
            ],
            {0, 1, 2, 3, 4, 5, 6, 7, 8},
        )
    )

    # ---- попередження
    add('<h2 id="warnings">Попередження</h2>')
    uniq = list(dict.fromkeys(data.warnings))
    add(
        '<ul class="warn">' + "".join(f"<li>{e(w)}</li>" for w in uniq) + "</ul>"
        if uniq
        else '<p class="ok">Немає.</p>'
    )

    page = (
        f'<!doctype html><html lang="uk"><head><meta charset="utf-8"><title>{e(spec.name)} — звіт</title>'
        f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{CSS}</style></head>'
        f"<body><main>{''.join(parts)}</main></body></html>"
    )
    path = out / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
