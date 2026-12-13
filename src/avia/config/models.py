"""Схеми вхідних файлів: project.yaml, settings.yaml, materials.yaml, components.yaml.

Одиниці: мм, г, градуси (поля з суфіксом ``_deg``), густина в кг/м³.
Координати: X назад, Y праворуч, Z вгору; початок у передній кромці кореневої нервюри.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]


class Strict(BaseModel):
    """База для всіх схем: невідомі поля є помилкою (ловить описки в YAML)."""

    # описи полів — з докстрінгів під полями (для JSON Schema: підказки в редакторі й форма)
    model_config = ConfigDict(extra="forbid", frozen=True, use_attribute_docstrings=True)


# --------------------------------------------------------------------------- settings


class Range(Strict):
    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Range:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min ({self.min}) більший за max ({self.max})")
        return self


class WingSettings(Strict):
    rib_pitch_max: Positive
    """Максимальна відстань між сусідніми нервюрами (уздовж панелі), мм."""
    spar_position: Annotated[float, Field(gt=0.1, lt=0.6)]
    """Положення лонжерона, частка хорди від передньої кромки."""
    dihedral_brace_length: Positive
    """Довжина накладки V з кожного боку стику, мм."""


class PartsSettings(Strict):
    min_web: Positive
    """Мінімальна ширина перемички між вирізами, мм."""
    engrave_text_height: Positive
    lightening_holes: bool
    jig_tab_width: Positive
    """Ширина стапельної ніжки, мм."""
    jig_tab_neck: Annotated[float, Field(gt=0, le=1)]
    """Ширина перешийка ніжки як частка її ширини (там вона відламується)."""
    jig_clearance: NonNegative
    """Зазор між найнижчою точкою нервюр панелі й площиною стапеля, мм."""


class FuselageSettings(Strict):
    ballast_bay_length: Positive
    servo_bay_length: Positive
    former_pitch_max: Positive
    former_min_inner_width: Positive
    former_rim: Positive
    former_tab_fraction: Annotated[float, Field(gt=0, lt=1)]
    dowel_diameter: Positive
    dowel_offset: Positive
    dowel_drop: Positive
    band_tension: Positive = 15.0
    """Сумарний натяг гумок кріплення крила на одній паличці, Н (≈ 3 офісні гумки)."""
    wing_locator: bool = True
    """Фіксатор крила W-LOC: пластина під коренем крила між бортами й шпангоутами під
    ПК і ЗК — задає положення крила й не дає йому зсуватися (wing-locator)."""
    wing_locator_clearance: Annotated[float, Field(ge=0)] = 0.5
    """Зазор фіксатора крила до шпангоутів і бортів з кожного боку, мм."""
    joint_doubler_overlap: Positive = 20.0
    """Борт, довший за лист, ріжеться під дублером: дублер перекриває стик щонайменше на
    стільки з кожного боку, мм."""
    joint_stagger: Positive = 40.0
    """Стик днища — не ближче за стільки від зони стиків бортів, щоб стики не лягли в
    один переріз, мм."""


class ThicknessRule(Strict):
    max_area: Positive
    """дм²."""
    thickness: Positive
    """Мінімальна рекомендована товщина листа, мм."""


class TailSettings(Strict):
    elevator_chord_fraction: Annotated[float, Field(gt=0, lt=1)]
    rudder_chord_fraction: Annotated[float, Field(gt=0, lt=1)]
    elevator_throw_deg: Annotated[float, Field(gt=0, le=45)]
    rudder_throw_deg: Annotated[float, Field(gt=0, le=60)]
    hinge_gap: Positive
    """Зазор між нерухомою частиною і рулем, мм."""
    hinge_pitch: Positive
    """Крок міток під CA-петлі, мм."""
    horn_base_length: Positive
    horn_hole_diameter: Positive
    thickness_by_area: Annotated[list[ThicknessRule], Field(min_length=1)]
    fin_tab_length: Positive = 12.0
    """Шипи кіля в пази стабілізатора: два по стільки мм (на ¼ і ¾ спільної хорди) — між
    пазами й кромками лишається суцільний стабілізатор; коротка спільна хорда — один шип."""


class ServoSettings(Strict):
    arm_radius: Positive
    """Плече качалки серво, мм."""
    throw_deg: Annotated[float, Field(gt=0, le=90)]
    """Хід качалки в кожен бік, градуси."""
    cutout_clearance: NonNegative


class FoamSettings(Strict):
    te_glue_width: Positive
    """Найменша довжина скосу й склейки низу й верху обшивки біля ЗК, мм (зазвичай скіс
    довший — від місця, де профіль тонший за дві обшивки)."""
    spar_position: Annotated[float, Field(gt=0.1, lt=0.6)]
    """Стінка лонжерона, частка хорди."""
    spar_joint_offset: Positive
    """Мінімальна відстань стику стінки від стиків обшивки (корінь, злами), мм."""
    rib_min_height: Positive
    """Найменша висота нервюри на лінії стінки лонжерона, мм: нижча — нервюра не
    вміщується (профіль затонкий для двох обшивок)."""
    rib_nose_min_height: Annotated[float, Field(ge=0)] = 0.0
    """Носок нервюри зрізається, де він нижчий за це, мм; 0 — нервюра йде до внутрішньої
    поверхні обшивки біля носка."""
    rib_tab_length: Annotated[float, Field(ge=0)] = 12.0
    """Виступи проміжних нервюр у наскрізні пази обшивки: довжина вздовж хорди, мм
    (0 — без виступів)."""
    rib_tab_offset: Positive = 15.0
    """Центр виступу позаду осі стінки лонжерона, мм."""
    rib_tab_lower_shorter: Annotated[float, Field(ge=0)] = 3.0
    """Нижній виступ нервюри коротший за верхній на стільки, мм (центр той самий): низ і верх
    нервюри розрізняються на око під час збирання."""
    spar_tab_length: Annotated[float, Field(ge=0)] = 12.0
    """Виступи стінки лонжерона зверху й знизу в наскрізні пази обшивки: довжина вздовж
    розмаху, мм (0 — без виступів)."""
    spar_tab_lower_shorter: Annotated[float, Field(ge=0)] = 3.0
    """Нижній виступ стінки коротший за верхній на стільки, мм (центр той самий): низ і верх
    стінки розрізняються на око під час збирання."""
    spar_tab_pitch: Annotated[float, Field(ge=0)] = 0.0
    """Найменша відстань між виступами стінки, мм; 0 — у кожному прольоті між нервюрами."""
    upper_tabs: bool = True
    """Виступи нервюр і стінки лонжерона й зверху (у пази верхньої половини обшивки);
    false — лише знизу: верх обшивки лягає на нервюри без пазів, нічим не прив'язаний до
    певного місця вздовж хорди, і зайва довжина йде до ЗК (підрізається на скосі)."""
    joint_rib_gap: Annotated[float, Field(ge=0)] = 0.3
    """Торцеві нервюри на стику з кутом V перпендикулярні своїм панелям і відсунуті від
    площини стику так, щоб не заходити за неї, плюс цей зазор, мм."""
    skin_neutral_depth: Annotated[float, Field(ge=0, le=2)] = 1.0
    """Де лист обшивки зберігає довжину при згині: глибина від зовнішньої поверхні в
    товщинах обшивки (0 — зовнішня, 0.5 — середина, 1 — внутрішня). Розгортка коротша за
    зовнішню довжину на глибина × товщина × кут повороту поверхні. 1.0 — за першим
    збиранням (XPS 3 мм: верхня ЗК виходила на 10–15 мм за нижню при розрахунку по
    зовнішній поверхні); уточнюється пробним згином. Спільне значення для низу й верху —
    якщо не задано окремих ``skin_neutral_depth_lower`` / ``_upper``."""
    skin_neutral_depth_lower: Annotated[float, Field(ge=0, le=2)] | None = None
    """Глибина для нижньої половини розгортки (від лінії згину до нижньої ЗК); не задано —
    ``skin_neutral_depth``. Нижню половину кладуть на виступи й притискають першою, верхню
    натягують через носок — лист може гнутися по-різному."""
    skin_neutral_depth_upper: Annotated[float, Field(ge=0, le=2)] | None = None
    """Глибина для верхньої половини (від лінії згину до верхньої ЗК); не задано —
    ``skin_neutral_depth``."""
    bend_strip_width: Annotated[float, Field(ge=20)] = 50.0
    """Ширина смужки пробного згину (і шматка стінки) уздовж розмаху, мм; дві нервюри — на
    ``bend_rib_inset`` від країв."""
    bend_rib_inset: Annotated[float, Field(gt=0)] = 10.0
    """Нервюри смужки пробного згину (дві) — на стільки від її країв до осі нервюри, мм."""
    skin_te_allowance_upper: Annotated[float, Field(ge=0)] = 0.0
    """Запас довжини верхньої половини розгортки за ЗК, мм: верх свідомо задовгий і
    підрізається під час сточування скосу (з ``upper_tabs: false`` — замість точного
    влучання в довжину)."""
    key_length: Annotated[float, Field(ge=0)] = 35.0
    """Ключ стику панелей: заходить у кожну панель на цю довжину від площини стику, мм;
    стінка лонжерона закінчується тут — між обшивками лишається кишеня під ключ (0 — без
    ключів і кишень)."""
    key_clearance: Annotated[float, Field(ge=0)] = 0.2
    """Зазор ключа стику до обшивки (зверху й знизу) і до торця стінки, мм: ключ гладкий і
    вставляється в уже закриту кишеню."""
    rib_tail_min_height: Annotated[float, Field(ge=0)] = 0.0
    """Хвостик нервюри зрізається, де він нижчий за це, мм; 0 — нервюра йде до місця, де
    сходяться обшивки (тонкий кінець лишається)."""
    modulus: Positive
    """Модуль пружності XPS, МПа (довідково; уточнюється тестом балки разом з міцністю)."""
    shear_modulus: Positive
    """Модуль зсуву XPS, МПа."""


class FreeFlightSettings(Strict):
    """Модель без керування (``layout.control: none``)."""

    fit_nose: bool = True
    """Підбирати довжину носа (вузли ``fuselage.side``/``plan`` з x < 0 масштабуються)."""
    nose_length: Range = Range(min=60)
    """Межі довжини носа від ПК крила, мм; без max — ``max_nose_to_tail`` × X стабілізатора."""
    max_nose_to_tail: Annotated[float, Field(gt=0)] = 0.75
    """Найдовший ніс як частка відстані від ПК крила до ПК стабілізатора."""
    trim_ballast: Annotated[float, Field(ge=0)] = 2.0
    """Баласт, що лишається для балансування в полі (можна додати й зняти), г."""


class TapeSettings(Strict):
    width: Positive
    thickness: Positive
    """мм, з клеєм."""
    g_per_dm2: Positive
    tensile_n_per_cm: Positive
    """Розривне зусилля на 1 см ширини, Н."""
    overlap: NonNegative
    """Перехлест сусідніх смуг, мм."""
    modulus: Positive
    """Модуль пружності плівки скотчу, МПа."""


class BuildSettings(Strict):
    glue_factor: Fraction
    """Маса клею як частка маси дерев'яних деталей."""
    covering_g_per_dm2: NonNegative
    """Поверхнева густина обтяжки, г/дм²."""


class StructureSettings(Strict):
    load_factor: Positive
    """Розрахункове перевантаження n."""
    safety_factor: Annotated[float, Field(ge=1)]
    compressive_strength: dict[str, Positive]
    """Допустима міцність на стиск уздовж волокон за видом матеріалу, МПа."""
    shear_strength: dict[str, Positive]
    """Допустима міцність на зсув (стінки), МПа."""


class SizingSettings(Strict):
    max_iterations: Annotated[int, Field(ge=1)]
    mass_tolerance: Positive
    """Збіжність ітерацій маси, г."""
    max_corrections: Annotated[int, Field(ge=0)]
    """Скільки разів автокорекція може змінювати параметри."""
    stab_scale: Range
    """Межі масштабу стабілізатора відносно заданого в project.yaml."""
    fin_scale: Range
    chord_scale: Range
    """Межі масштабу хорд крила."""
    re_step: Positive
    """Крок сітки Re для поляр; між вузлами — суміш двох сусідніх."""


class CriteriaSettings(Strict):
    static_margin: Range
    """Статичний запас, частка САХ."""
    vh: Range
    vv: Range
    spiral_b: Range
    wing_loading: Range
    """Навантаження на крило, г/дм²."""
    stall_speed: Range
    """Швидкість зриву, м/с."""
    ballast_fraction: Range
    """Частка баласту в загальній масі."""


class CombSettings(Strict):
    delta: Positive
    """Пази гребінки від t − delta до t + delta, мм."""
    step: Positive


class NestingSettings(Strict):
    part_spacing: NonNegative
    sheet_margin: NonNegative
    group_by: Literal["auto", "assembly", "none"] = "auto"
    """Розкладка за групами складання (кожна частина крила, оперення, фюзеляж — на власних
    листах): assembly — так, none — усе разом за матеріалом, auto — assembly для крила
    foam_wrap, none для наборного."""


class AeroSettings(Strict):
    ncrit: Positive
    """Критерій переходу e^N для XFOIL (9 — звичайні умови, 5–7 — турбулентне повітря)."""
    alpha_min: float
    alpha_max: float
    alpha_step: Positive
    """Діапазон і крок кута атаки для поляр, градуси."""
    air_density: Positive
    """кг/м³."""
    eta_h: Annotated[float, Field(gt=0, le=1.2)]
    """Відношення швидкісного напору на оперенні до набігаючого."""
    cd0_extra: NonNegative
    """Шкідливий опір (фюзеляж, оперення, вузли), віднесений до площі крила."""
    cl_margin: Annotated[float, Field(gt=0, lt=1)]
    """Розрахунковий CL не більший за цю частку CLmax крила."""
    xfoil_timeout: Positive = 120.0
    """Найдовше очікування однієї поляри XFOIL, с (при малих Re XFOIL інколи не сходиться й
    зависає)."""
    np_bias: float
    """Поправка NP (частка САХ): аналітична модель дає NP позаду AVL (задача 06)."""
    fuselage_kf: NonNegative
    """Емпіричний K_f внеску фюзеляжу в NP (Perkins & Hage), на градус."""
    tail_cl_alpha_factor: Annotated[float, Field(gt=0, le=1)]
    """dCl/dα пластини оперення як частка 2π."""
    tail_cl_max: Positive
    tail_cd0: Positive

    @model_validator(mode="after")
    def _range(self) -> AeroSettings:
        if not self.alpha_min < 0 < self.alpha_max:
            raise ValueError("діапазон alpha_min..alpha_max має містити 0")
        return self


class Settings(Strict):
    wing: WingSettings
    aero: AeroSettings
    parts: PartsSettings
    fuselage: FuselageSettings
    tail: TailSettings
    servo: ServoSettings
    foam: FoamSettings
    tape: TapeSettings
    free_flight: FreeFlightSettings = FreeFlightSettings()
    build: BuildSettings
    structure: StructureSettings
    sizing: SizingSettings
    criteria: CriteriaSettings
    comb: CombSettings
    nesting: NestingSettings


# -------------------------------------------------------------------------- materials


class MaterialKind(StrEnum):
    balsa = "balsa"
    plywood = "plywood"
    foam = "foam"
    pine = "pine"
    basswood = "basswood"
    carbon = "carbon"
    steel = "steel"
    other = "other"


class Thickness(Strict):
    nominal: Positive
    measured: Positive
    """Виміряна товщина; саме вона йде в розрахунок пазів."""

    @model_validator(mode="after")
    def _plausible(self) -> Thickness:
        if abs(self.measured - self.nominal) > 0.25 * self.nominal:
            raise ValueError(
                f"виміряна товщина {self.measured} відрізняється від номінальної "
                f"{self.nominal} більш ніж на 25% — перевірте вимір"
            )
        return self


class SheetSize(Strict):
    length: Positive
    width: Positive


class LaserParams(Strict):
    kerf: NonNegative
    """Ширина пропилу, мм."""
    fit_clearance: float
    """Додаток до виміряної товщини для ширини паза, мм; від'ємний дає натяг."""


class _MaterialBase(Strict):
    id: Annotated[str, Field(min_length=1)]
    name: str | None = None
    kind: MaterialKind
    density: Positive
    """кг/м³."""


class SheetMaterial(_MaterialBase):
    """Лист, з якого лазер вирізає деталі."""

    stock: Literal["sheet"]
    thickness: Thickness
    size: SheetSize
    grain: Literal["length", "width", "none"]
    """Напрямок волокон відносно листа."""
    laser: LaserParams


class StripSection(Strict):
    width: Positive
    height: Positive


class StripMaterial(_MaterialBase):
    """Рейка постійного перерізу; лазером не ріжеться (ADR-0006)."""

    stock: Literal["strip"]
    section: StripSection
    length: Positive


class RodMaterial(_MaterialBase):
    """Круглий пруток (карбон, дріт, буковий штир)."""

    stock: Literal["rod"]
    diameter: Positive
    length: Positive


Material = Annotated[SheetMaterial | StripMaterial | RodMaterial, Field(discriminator="stock")]


class MaterialsFile(Strict):
    materials: list[Material]


# ------------------------------------------------------------------------- components


class ComponentKind(StrEnum):
    servo = "servo"
    receiver = "receiver"
    battery = "battery"
    switch = "switch"
    horn = "horn"
    """Покупний кабанчик (``holes`` — висоти отворів над поверхнею руля)."""
    servo_tray = "servo_tray"
    """Покупна рамка серво."""
    other = "other"


class Size3(Strict):
    x: Positive
    y: Positive
    z: Positive


class Component(Strict):
    id: Annotated[str, Field(min_length=1)]
    name: str | None = None
    kind: ComponentKind
    mass: Positive
    """Реальна маса, г."""
    size: Size3 | None = None
    holes: list[Positive] = []
    """Для кабанчика: висоти отворів над поверхнею руля, мм."""

    @model_validator(mode="after")
    def _horn_holes(self) -> Component:
        if self.kind is ComponentKind.horn and not self.holes:
            raise ValueError("кабанчик (kind: horn) має мати holes — висоти отворів, мм")
        return self


class ComponentsFile(Strict):
    components: list[Component]


# ---------------------------------------------------------------------------- project


class ModelType(StrEnum):
    glider = "glider"
    electric = "electric"


class MotorPosition(StrEnum):
    none = "none"
    tractor = "tractor"
    pusher = "pusher"


class ControlMode(StrEnum):
    rc = "rc"
    """Радіокерування: серво, приймач, акумулятор, рулі, тяги."""
    none = "none"
    """Вільний політ: без керування; модель збалансована й стійка сама."""


class WingPosition(StrEnum):
    high = "high"
    mid = "mid"
    low = "low"
    parasol = "parasol"


class TailType(StrEnum):
    conventional = "conventional"
    t_tail = "t_tail"
    v_tail = "v_tail"
    twin_boom = "twin_boom"


class Layout(Strict):
    motor: MotorPosition
    wing_position: WingPosition
    tail: TailType
    control: ControlMode = ControlMode.rc


class LaserBed(Strict):
    x: Positive
    y: Positive


class Laser(Strict):
    bed: LaserBed


class ProjectFiles(Strict):
    """Шляхи відносно project.yaml."""

    materials: str = "materials.yaml"
    components: str = "components.yaml"
    airfoils: str = "airfoils"
    """Тека з власними .dat; перекриває вбудовані профілі з тією самою назвою."""
    settings: str | None = "settings.yaml"
    """Перевизначення вбудованих налаштувань; якщо файлу немає, беруться вбудовані."""
    calibration: str | None = "calibration.yaml"
    """Фактичні виміри після вирізки, збирання й польотів; якщо файлу немає — без калібрування."""


class WingPanel(Strict):
    length: Positive
    """Довжина панелі по розмаху (проєкція на Y), мм."""
    tip_chord: Positive
    sweep_deg: Annotated[float, Field(ge=-45, le=45)] = 0.0
    """Стрілоподібність за лінією 25% хорди."""
    dihedral_deg: Annotated[float, Field(ge=-15, le=30)] = 0.0
    twist_deg: Annotated[float, Field(ge=-10, le=10)] = 0.0
    """Закрутка на кінці панелі відносно кореня крила; вісь — задня кромка."""
    tip_airfoil: str | None = None
    """Профіль на кінці панелі; якщо не задано, такий самий, як на її початку."""


class WingConstruction(StrEnum):
    built_up = "built_up"
    """Наборне: нервюри, рейки ПК/ЗК, полиці лонжерона, обшивка D-box (бальза)."""
    foam_wrap = "foam_wrap"
    """XPS: обгортальна обшивка зі скотчем, стінка лонжерона «у замок» (ADR-0008)."""


# матеріали, обов'язкові для кожного типу крила
WING_ROLES: dict[WingConstruction, tuple[str, ...]] = {
    WingConstruction.built_up: (
        "rib",
        "heavy_rib",
        "spar_cap",
        "shear_web",
        "leading_edge",
        "trailing_edge",
        "sheeting",
        "dihedral_brace",
    ),
    WingConstruction.foam_wrap: ("rib", "heavy_rib", "skin", "spar_web"),
}


class WingMaterials(Strict):
    """Обов'язковий набір залежить від ``wing.construction`` (див. ``WING_ROLES``)."""

    rib: str
    heavy_rib: str
    spar_cap: str | None = None
    shear_web: str | None = None
    leading_edge: str | None = None
    trailing_edge: str | None = None
    sheeting: str | None = None
    dihedral_brace: str | None = None
    skin: str | None = None
    """foam_wrap: обгортальна обшивка."""
    spar_web: str | None = None
    """foam_wrap: стінка лонжерона."""


class Wing(Strict):
    construction: WingConstruction = WingConstruction.built_up
    root_chord: Positive
    root_airfoil: Annotated[str, Field(min_length=1)]
    panels: Annotated[list[WingPanel], Field(min_length=1, max_length=3)]
    materials: WingMaterials

    @model_validator(mode="after")
    def _construction(self) -> Wing:
        missing = [r for r in WING_ROLES[self.construction] if getattr(self.materials, r) is None]
        if missing:
            raise ValueError(
                f"для construction: {self.construction} потрібні матеріали: "
                + ", ".join(f"materials.{r}" for r in missing)
            )
        if self.construction is WingConstruction.foam_wrap:
            if len(self.panels) > 2:
                raise ValueError("foam_wrap: не більше 2 панелей на половину крила")
            twisted = [i for i, p in enumerate(self.panels) if p.twist_deg != 0]
            if twisted:
                raise ValueError(
                    "foam_wrap: закрутка має бути 0 (XPS гнеться, кут не витримати) — "
                    f"panels[{twisted[0]}].twist_deg"
                )
        return self


class FuselageMaterials(Strict):
    side: str
    former: str
    doubler: str
    bottom: str
    deck: str
    """Верхня палуба позаду крила й люк спереду."""


class SidePoint(Strict):
    x: float
    """X від передньої кромки кореня крила, мм (ніс — від'ємний)."""
    top: float
    bottom: float
    """Z верху й низу борту відносно осі фюзеляжу, мм."""

    @model_validator(mode="after")
    def _order(self) -> SidePoint:
        if self.top <= self.bottom:
            raise ValueError(f"top ({self.top}) має бути вище за bottom ({self.bottom})")
        return self


class PlanPoint(Strict):
    x: float
    width: Positive
    """Зовнішня ширина фюзеляжу, мм."""


def _increasing_x(points: list, name: str) -> None:
    xs = [p.x for p in points]
    if any(b <= a for a, b in zip(xs, xs[1:], strict=False)):
        raise ValueError(f"{name}: x має строго зростати")


class Fuselage(Strict):
    """Коробчастий фюзеляж: бічний профіль і ширина в плані по X (лінійно між точками).

    Перша точка — ніс, остання — кінець фюзеляжу; обидва списки мають ті самі крайні X.
    """

    side: Annotated[list[SidePoint], Field(min_length=2)]
    plan: Annotated[list[PlanPoint], Field(min_length=2)]
    materials: FuselageMaterials

    @model_validator(mode="after")
    def _consistent(self) -> Fuselage:
        _increasing_x(self.side, "fuselage.side")
        _increasing_x(self.plan, "fuselage.plan")
        if (self.side[0].x, self.side[-1].x) != (self.plan[0].x, self.plan[-1].x):
            raise ValueError(
                "fuselage.side і fuselage.plan мають починатися й закінчуватися на тих самих x"
            )
        if not self.side[0].x < 0 < self.side[-1].x:
            raise ValueError("ніс фюзеляжу має бути попереду крила (x < 0), а кінець — позаду")
        return self


class Surface(Strict):
    """Плоска несуча поверхня оперення (половина задається симетрично)."""

    x_le: float
    """X передньої кромки кореня, мм."""
    root_chord: Positive
    tip_chord: Positive
    span: Positive
    """Для стабілізатора — повний розмах; для кіля — висота."""
    sweep_deg: Annotated[float, Field(ge=0, le=60)] = 0.0
    """Стрілоподібність передньої кромки."""


class TailMaterials(Strict):
    stabilizer: str
    fin: str
    horn: str | None = None
    """Матеріал вирізного кабанчика; або ``components.horn`` — покупний."""
    servo_mount: str | None = None
    """Матеріал вирізної рамки серво; або ``components.servo_tray`` — покупна."""
    pushrod: str | None = None
    """Тяги; обов'язкові для ``layout.control: rc``."""


class Tail(Strict):
    stabilizer: Surface
    fin: Surface
    materials: TailMaterials


class ComponentRefs(Strict):
    servos: list[str] = []
    """Обов'язкові (≥ 1) для ``layout.control: rc``."""
    receiver: str | None = None
    battery: str | None = None
    horn: str | None = None
    """Покупний кабанчик (замість ``tail.materials.horn``)."""
    servo_tray: str | None = None
    """Покупна рамка серво (замість ``tail.materials.servo_mount``)."""


class AssemblyStep(Strict):
    pattern: Annotated[str, Field(min_length=1)]
    """Шаблон id деталі/тіла (fnmatch), напр. "W-R0*" або "F-SIDE*"."""
    step: Annotated[int, Field(ge=1)]


class AssemblyOrder(Strict):
    """Перевизначення порядку збирання (необов'язкове)."""

    steps: list[AssemblyStep] = []
    titles: dict[int, str] = {}


class ProjectSpec(Strict):
    """Вміст project.yaml."""

    name: Annotated[str, Field(min_length=1)]
    type: ModelType
    preset: Literal["thermal"] = "thermal"
    span: Positive
    """Повний розмах, мм."""
    layout: Layout
    laser: Laser
    files: ProjectFiles = ProjectFiles()
    wing: Wing
    fuselage: Fuselage
    tail: Tail
    components: ComponentRefs = ComponentRefs()
    assembly: AssemblyOrder = AssemblyOrder()
    _control_notes: tuple[str, ...] = PrivateAttr(default=())

    @property
    def free_flight(self) -> bool:
        return self.layout.control is ControlMode.none

    @property
    def control_notes(self) -> tuple[str, ...]:
        """Попередження про вказані, але проігноровані елементи керування."""
        return self._control_notes

    @model_validator(mode="after")
    def _mvp_scope(self) -> ProjectSpec:
        unsupported = []
        if self.type is not ModelType.glider:
            unsupported.append(f"type: {self.type} (поки лише glider)")
        if self.layout.motor is not MotorPosition.none:
            unsupported.append(f"layout.motor: {self.layout.motor} (поки лише none)")
        if self.layout.wing_position is not WingPosition.high:
            unsupported.append(
                f"layout.wing_position: {self.layout.wing_position} (поки лише high)"
            )
        if self.layout.tail is not TailType.conventional:
            unsupported.append(f"layout.tail: {self.layout.tail} (поки лише conventional)")
        if unsupported:
            raise ValueError("ще не підтримується: " + "; ".join(unsupported))
        return self

    @model_validator(mode="after")
    def _control(self) -> ProjectSpec:
        c, tm = self.components, self.tail.materials
        if self.free_flight:
            given = [
                key
                for key, val in (
                    ("components.servos", c.servos),
                    ("components.receiver", c.receiver),
                    ("components.battery", c.battery),
                    ("components.horn", c.horn),
                    ("components.servo_tray", c.servo_tray),
                    ("tail.materials.horn", tm.horn),
                    ("tail.materials.servo_mount", tm.servo_mount),
                    ("tail.materials.pushrod", tm.pushrod),
                )
                if val
            ]
            if given:
                # прибрати, щоб решта програми їх не бачила
                object.__setattr__(self, "components", ComponentRefs())
                object.__setattr__(
                    self,
                    "tail",
                    self.tail.model_copy(
                        update={
                            "materials": tm.model_copy(
                                update={"horn": None, "servo_mount": None, "pushrod": None}
                            )
                        }
                    ),
                )
                self._control_notes = ("layout.control: none — ігнорується: " + ", ".join(given),)
            return self

        missing = [
            key
            for key, val in (
                ("components.servos", c.servos),
                ("components.receiver", c.receiver),
                ("components.battery", c.battery),
                ("tail.materials.pushrod", tm.pushrod),
            )
            if not val
        ]
        if missing:
            raise ValueError(
                "для layout.control: rc потрібні: "
                + ", ".join(missing)
                + " (або layout.control: none — модель без керування)"
            )
        pairs = (
            ("tail.materials.horn", tm.horn, "components.horn", c.horn),
            ("tail.materials.servo_mount", tm.servo_mount, "components.servo_tray", c.servo_tray),
        )
        for made_key, made, bought_key, bought in pairs:
            if (made is None) == (bought is None):
                raise ValueError(
                    f"вкажіть рівно одне: {made_key} (вирізати) або {bought_key} (покупний)"
                )
        return self

    @model_validator(mode="after")
    def _panels_fill_half_span(self) -> ProjectSpec:
        half = self.span / 2
        total = sum(p.length for p in self.wing.panels)
        if abs(total - half) > 0.5:
            raise ValueError(
                f"сума wing.panels[].length = {total:g} мм, а має дорівнювати "
                f"половині розмаху {half:g} мм"
            )
        return self


# ------------------------------------------------------------------------ calibration


class CombResult(Strict):
    """Результат калібрувальної гребінки (``avia comb``)."""

    material: str
    best_clearance: float | None = None
    """Підпис паза з найкращою посадкою, мм (стає ``fit_clearance``)."""
    tab_width: Positive | None = None
    """Виміряна ширина шипа-зразка (номінал 10.00), мм."""


class Weighing(Strict):
    """Зважені вирізані деталі (без клею й обтяжки)."""

    parts: Annotated[list[str], Field(min_length=1)]
    """id деталей або шаблони (fnmatch), напр. ["W-R0*"]."""
    count: Annotated[int, Field(ge=1)] = 1
    """Скільки штук на вагах разом (для пари однакових деталей — 2)."""
    mass: Positive
    """г."""


class AssemblyWeighing(Strict):
    """Зважений вузол після склеювання, до обтяжки — калібрує частку клею."""

    name: str
    groups: Annotated[list[Literal["wing", "fuselage", "tail"]], Field(min_length=1)]
    mass: Positive


class ModelMeasurement(Strict):
    mass: Positive
    """Готова модель з компонентами й баластом, г."""
    ballast: NonNegative = 0.0
    """Скільки баласту фактично стоїть, г."""
    cg_x: float | None = None
    """Виміряний ЦТ від ПК кореня крила, мм."""


class FlightTrim(Strict):
    cg_x: float
    """ЦТ після підгонки польотами (модель летить так, як задумано), мм від ПК кореня."""
    note: str | None = None


class BeamTest(Strict):
    """Тест балки: смуга листа зі скотчем знизу на двох опорах, вантаж у центрі до зламу."""

    material: str
    span: Positive
    """Відстань між опорами, мм."""
    width: Positive
    """Ширина смуги, мм."""
    load: Positive
    """Вантаж у центрі, при якому балка зламалась, г."""


class BendTest(Strict):
    """Пробний згин обшивки (avia comb → bend-*.dxf): смужка на двох нервюрах і стінці,
    загнута по носку."""

    delta: float
    """На скільки мм верхній кінець смужки виходить за нижній біля ЗК (не доходить — від'ємне)."""
    depth: float | None = None
    """Глибина, з якою вирізано смужку (D на смужці; для обох половин); за замовчуванням —
    поточне значення."""
    depth_lower: float | None = None
    """Глибина нижньої половини, з якою вирізано смужку (D<низ>/<верх> на смужці — перше
    число); за замовчуванням — ``depth`` або поточне значення."""
    depth_upper: float | None = None
    """Глибина верхньої половини (D<низ>/<верх> — друге число)."""
    te_allowance_upper: float | None = None
    """Запас верху за ЗК, з яким вирізано смужку (+N на смужці), мм; за замовчуванням —
    поточний ``foam.skin_te_allowance_upper``. Віднімається від ``delta``."""
    fold_offset: float | None = None
    """На скільки мм лінія згину лягла за найпередню точку носка на верхню поверхню, коли
    нижні пази сидять на нижніх виступах (на нижню — від'ємне). Уточнює глибину нижньої
    половини; не задано — нижня вважається правильною, уточнюється лише верхня."""


class CalibrationFile(Strict):
    comb: list[CombResult] = []
    beam_tests: list[BeamTest] = []
    bend_tests: list[BendTest] = []
    weighed: list[Weighing] = []
    assemblies: list[AssemblyWeighing] = []
    model: ModelMeasurement | None = None
    flight: FlightTrim | None = None
