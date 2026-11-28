import html
import re
from pathlib import Path

from avia.cli import main
from avia.config import load_project


def run(example_dir: Path, settings: str | None = None) -> tuple[int, str]:
    if settings:
        (example_dir / "settings.yaml").write_text(settings, encoding="utf-8")
    code = main(["design", str(example_dir / "project.yaml")])
    return code, html.unescape((example_dir / "out" / "report.html").read_text(encoding="utf-8"))


def test_report_lists_every_criterion_with_threshold(example_dir):
    code, page = run(example_dir)
    assert code == 0
    assert "✅ Модель проходить усі критерії" in page
    project = load_project(example_dir / "project.yaml")
    for title in (
        "Статичний запас",
        "Об'єм стабілізатора Vh",
        "Об'єм кіля Vv",
        "Спіральна стійкість B",
        "Навантаження на крило",
        "Швидкість зриву",
        "Частка баласту",
        "Міцність лонжерона",
    ):
        assert title in page, title
    sm = project.settings.criteria.static_margin
    assert f"{sm.min:.0%}…{sm.max:.0%} САХ" in page
    assert "≤ 25 г/дм²" in page


def test_report_has_cg_mark_and_sections(example_dir):
    _, page = run(example_dir)
    assert re.search(r"<b>[\d. ]+ мм від ПК кореня</b>", page)
    for anchor in (
        "criteria",
        "flight",
        "mass",
        "strength",
        "geometry",
        "production",
        "iterations",
        "warnings",
    ):
        assert f'id="{anchor}"' in page
    assert "Автокорекція" in page and "розмах стабілізатора" in page
    assert "<svg" in page  # графік напружень у полиці


def test_report_links_resolve(example_dir):
    _, page = run(example_dir)
    out = example_dir / "out"
    links = re.findall(r'href="([^"#]+)"', page)
    assert "viewer.html" in links and "bom.csv" in links
    assert any(link.startswith("sheets/") for link in links)
    for link in links:
        assert (out / link).is_file(), link


def test_report_written_when_criteria_fail(example_dir):
    code, page = run(example_dir, "criteria:\n  spiral_b: {min: 50}\n")
    assert code == 3
    assert "❌ Не виконано" in page and "Спіральна стійкість" in page
    assert "Поради" in page and "поліедр" in page
