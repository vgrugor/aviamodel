"""Бібліотека профілів: тека проєкту → вбудовані .dat → генератор NACA."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from ..config import Issue, Project
from .geometry import Airfoil, AirfoilError
from .io import parse_dat, read_dat
from .naca import NACA4, naca4


class AirfoilLibrary:
    """Пошук профілю за назвою (без урахування регістру, без розширення).

    Порядок: теки користувача (у порядку передачі), вбудовані профілі, NACA 4-digit.
    Профіль у теці проєкту перекриває вбудований з тією самою назвою.
    """

    def __init__(self, search_dirs: list[Path] | None = None):
        self._dirs = [d for d in (search_dirs or []) if d.is_dir()]
        self._cache: dict[str, Airfoil] = {}

    @classmethod
    def for_project(cls, project: Project) -> AirfoilLibrary:
        return cls([project.base_dir / project.spec.files.airfoils])

    def get(self, name: str) -> Airfoil:
        key = name.strip().lower()
        if key not in self._cache:
            self._cache[key] = self._load(key)
        return self._cache[key]

    def _load(self, key: str) -> Airfoil:
        for d in self._dirs:
            for path in d.iterdir():
                if path.suffix.lower() == ".dat" and path.stem.lower() == key:
                    return read_dat(path, key)
        builtin = resources.files("avia.defaults").joinpath("airfoils", f"{key}.dat")
        if builtin.is_file():
            return parse_dat(builtin.read_text(encoding="utf-8"), key)
        m = NACA4.match(key)
        if m:
            return naca4(key[4:])
        raise KeyError(key)

    def available(self) -> list[str]:
        names = {p.stem.lower() for d in self._dirs for p in d.glob("*.dat")}
        names |= {
            Path(p.name).stem.lower()
            for p in resources.files("avia.defaults").joinpath("airfoils").iterdir()
            if p.name.lower().endswith(".dat")
        }
        return sorted(names)


def check_project_airfoils(project: Project, library: AirfoilLibrary) -> list[Issue]:
    """Усі профілі, на які посилається project.yaml, мають знаходитися й читатися."""
    refs = [("wing.root_airfoil", project.spec.wing.root_airfoil)]
    refs += [
        (f"wing.panels[{i}].tip_airfoil", p.tip_airfoil)
        for i, p in enumerate(project.spec.wing.panels)
        if p.tip_airfoil
    ]
    file = str(project.base_dir / "project.yaml")
    issues = []
    for path, name in refs:
        try:
            library.get(name)
        except KeyError:
            issues.append(
                Issue(
                    file,
                    path,
                    f"профіль '{name}' не знайдено (тека {project.spec.files.airfoils}/, "
                    f"вбудовані: {', '.join(library.available())}, або nacaXXXX)",
                )
            )
        except AirfoilError as e:
            issues.append(Issue(file, path, str(e)))
    return issues
