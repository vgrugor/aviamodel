"""``avia serve``: локальний сервер інтерфейсу на стандартній бібліотеці (задача ui/02).

Слухає лише 127.0.0.1 — інтерфейс для цього комп'ютера, не для мережі. Одна тека —
один проєкт. API:

- ``GET /`` — сторінка інтерфейсу;
- ``GET /api/project`` — вміст YAML-файлів проєкту (як JSON), стан перевірки, наявні
  результати в ``out/``;
- ``GET /api/schema`` — JSON Schema вхідних файлів (``config.schema``);
- ``GET /out/<шлях>`` — файли результатів; шляхи поза ``out/`` не віддаються;
- ``POST /api/validate`` — перевірити дані форми (``{"data": {...}}``) без запису: помилки
  з файлом і шляхом поля;
- ``POST /api/save`` — перевірити й записати у YAML (коментарі й форма запису
  зберігаються, ``ui.yamlio``); з помилками нічого не записується;
- ``POST /api/generate`` — зберегти й запустити ``avia design`` у фоні (``ui.jobs``);
  одночасно один запуск (інакше 409); ``GET /api/job?since=N`` — стан і нові рядки виводу;
- ``POST /api/survey`` — зберегти й запустити підбір профілю (``avia airfoils``) у фоні —
  той самий механізм і обмеження «один запуск», що й генерація;
- ``GET /api/sheet/<файл>.svg``, ``/api/comb/<файл>.svg`` — попередній перегляд DXF листа
  чи гребінки;
- ``POST /api/comb`` — калібрувальні гребінки (як ``avia comb``) в ``out/comb/``;
- ``POST /api/open-out`` — відкрити теку ``out/`` у файловому менеджері;
- ``GET /api/templates``, ``POST /api/new`` — новий проєкт із шаблону (``avia.templates``);
  сервер перемикається на нього (не під час генерації).

POST-запити приймаються лише з цієї ж сторінки (заголовок ``Origin``, якщо він є, має
збігатися з адресою сервера) — інші сайти в браузері не можуть ними скористатися.
"""

from __future__ import annotations

import json
import mimetypes
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import yaml

from ..config import ConfigError, load_project, validate_data
from ..config.schema import all_schemas

HOST = "127.0.0.1"
MAX_BODY = 2_000_000
FILE_KEYS = ("project", "materials", "components", "settings", "calibration")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("image/vnd.dxf", ".dxf")


def _read(path: Path) -> Any:
    if not path.is_file():
        return None
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


class Workspace:
    """Тека проєкту, з якою працює сервер."""

    def __init__(self, base: Path) -> None:
        self.switch(base)

    def switch(self, base: Path) -> None:
        base = Path(base)
        self.base = (base.parent if base.is_file() else base).resolve()
        self.out = self.base / "out"

    def file_paths(self) -> dict[str, Path | None]:
        """Шляхи вхідних файлів: з ``files:`` у project.yaml, інакше — стандартні імена."""
        names = {
            "materials": "materials.yaml",
            "components": "components.yaml",
            "settings": "settings.yaml",
            "calibration": "calibration.yaml",
        }
        project = _read(self.base / "project.yaml") or {}
        files = project.get("files") or {}
        out: dict[str, Path | None] = {"project": self.base / "project.yaml"}
        for key, default in names.items():
            name = files.get(key, default)
            out[key] = None if name is None else self.base / name
        return out

    def project_data(self) -> dict[str, Any]:
        paths = self.file_paths()
        data = {k: (_read(p) if p is not None else None) for k, p in paths.items()}
        issues: list[dict[str, str]] = []
        try:
            load_project(self.base / "project.yaml")
        except ConfigError as e:
            issues = [{"file": i.file, "path": i.path, "message": i.message} for i in e.issues]
        except Exception as e:  # noqa: BLE001 — показати будь-яку помилку завантаження
            issues = [{"file": "", "path": "", "message": str(e)}]
        outputs = [
            name
            for name in (
                "report.html",
                "viewer.html",
                "bom.csv",
                "model.glb",
                "summary.json",
                "parts.json",
                "airfoils.json",
                "sheets.json",
            )
            if (self.out / name).is_file()
        ]
        sheets = sorted(p.name for p in (self.out / "sheets").glob("*.dxf"))
        combs = sorted(p.name for p in (self.out / "comb").glob("*.dxf"))
        from ..airfoil import AirfoilLibrary

        afdir = ((data["project"] or {}).get("files") or {}).get("airfoils", "airfoils")
        airfoils = AirfoilLibrary([self.base / afdir]).available()
        return {
            "name": (data["project"] or {}).get("name", self.base.name),
            "dir": str(self.base),
            "files": {k: (str(p.relative_to(self.base)) if p else None) for k, p in paths.items()},
            "data": data,
            "valid": not issues,
            "issues": issues,
            "outputs": outputs,
            "sheets": sheets,
            "combs": combs,
            "airfoils": airfoils,
        }

    def save(self, data: dict[str, Any]) -> tuple[list[str], list[dict[str, str]]]:
        """Записати дані форми; повертає (змінені файли, помилки). З помилками — без запису."""
        from .yamlio import save_yaml

        issues = validate_data(data)
        if issues:
            return [], [{"file": i.file, "path": i.path, "message": i.message} for i in issues]
        paths = self.file_paths()
        written = []
        for key in ("project", "materials", "components", "settings", "calibration"):
            if key not in data:
                continue
            path = paths.get(key)
            value = data[key]
            if path is None:
                if value:
                    return written, [
                        {"file": key, "path": "", "message": f"файл {key} вимкнено в files:"}
                    ]
                continue
            if key in ("settings", "calibration") and not value and not path.is_file():
                continue  # нічого не перевизначено / не виміряно — файл не потрібен
            if save_yaml(path, value):
                written.append(str(path.relative_to(self.base)))
        return written, []

    def out_file(self, rel: str) -> Path | None:
        """Файл з ``out/`` або ``None``, якщо шлях виходить за ``out/`` чи файлу немає."""
        root = self.out.resolve()
        target = (root / rel).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return None
        return target


def _static(name: str) -> bytes:
    return resources.files("avia.ui").joinpath("static", name).read_bytes()


def _open_folder(path: Path) -> None:
    import os
    import subprocess
    import sys

    if sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    elif sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


def make_server(base: Path, port: int = 0) -> ThreadingHTTPServer:
    from .dxfsvg import dxf_to_svg
    from .jobs import Job

    ws = Workspace(base)
    job = Job()

    class Handler(BaseHTTPRequestHandler):
        server_version = "Avia"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # без журналу кожного запиту в консолі

        def _send(self, status: HTTPStatus, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            url = urlsplit(self.path)
            path = unquote(url.path)
            if path == "/api/job":
                since = int((parse_qs(url.query).get("since") or ["0"])[0] or 0)
                self._json(job.snapshot(max(0, since)))
                return
            kind = next((k for k in ("sheet", "comb") if path.startswith(f"/api/{k}/")), None)
            if kind and path.endswith(".svg"):
                name = path[len(f"/api/{kind}/") : -len(".svg")]
                folder = "sheets" if kind == "sheet" else "comb"
                target = ws.out_file(f"{folder}/{name}")
                if target is None or "/" in name or target.suffix.lower() != ".dxf":
                    self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                    return
                svg = dxf_to_svg(target, fit_parts=kind == "comb")
                self._send(HTTPStatus.OK, svg.encode(), "image/svg+xml")
                return
            if path == "/api/templates":
                from ..templates import TEMPLATES

                self._json(
                    {
                        "templates": [{"key": t.key, "title": t.title} for t in TEMPLATES.values()],
                        "parent": str(ws.base.parent),
                    }
                )
                return
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, _static("index.html"), "text/html; charset=utf-8")
            elif path == "/api/project":
                self._json(ws.project_data())
            elif path == "/api/schema":
                self._json(all_schemas())
            elif path.startswith("/out/"):
                target = ws.out_file(path[len("/out/") :])
                if target is None:
                    self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
                    return
                ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if ctype.startswith("text/"):
                    ctype += "; charset=utf-8"
                self._send(HTTPStatus.OK, target.read_bytes(), ctype)
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def _same_origin(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True  # не браузер з іншого сайту (curl, тести)
            port = self.server.server_address[1]
            return origin in (f"http://{HOST}:{port}", f"http://localhost:{port}")

        def _body(self) -> Any:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                raise ValueError("порожній або завеликий запит")
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_POST(self) -> None:  # noqa: N802
            if not self._same_origin():
                self._send(HTTPStatus.FORBIDDEN, b"forbidden", "text/plain")
                return
            path = urlsplit(self.path).path
            try:
                body = self._body()
            except (ValueError, UnicodeDecodeError) as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
                return
            if path in ("/api/generate", "/api/survey"):
                kind = "design" if path == "/api/generate" else "airfoils"
                if job.state == "running":
                    self._json(
                        {"error": "вже йде генерація чи підбір профілю — дочекайтеся завершення"},
                        HTTPStatus.CONFLICT,
                    )
                    return
                written, issues = ws.save(body.get("data") or {})
                if issues:
                    self._json({"written": [], "issues": issues}, HTTPStatus.UNPROCESSABLE_ENTITY)
                    return
                only = [str(n) for n in body.get("only") or [] if str(n).isidentifier()]
                extra = ("--only", *only) if kind == "airfoils" and only else ()
                if not job.start(ws.base / "project.yaml", kind, extra):
                    self._json(
                        {"error": "вже йде генерація чи підбір профілю — дочекайтеся завершення"},
                        HTTPStatus.CONFLICT,
                    )
                    return
                self._json({"written": written, "issues": [], "started": True})
            elif path == "/api/new":
                from ..config import ConfigError
                from ..templates import NewProjectError, create_project

                if job.state == "running":
                    self._json({"error": "дочекайтеся завершення генерації"}, HTTPStatus.CONFLICT)
                    return
                folder = str(body.get("dir") or "").strip()
                if not folder:
                    self._json({"error": "вкажіть теку"}, HTTPStatus.BAD_REQUEST)
                    return
                target = Path(folder).expanduser()
                if not target.is_absolute():
                    target = ws.base.parent / target
                try:
                    created = create_project(target, str(body.get("template")), body.get("name"))
                except (NewProjectError, ConfigError, OSError) as e:
                    self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
                    return
                ws.switch(created.parent)
                job.reset()
                self._json({"dir": str(ws.base)})
            elif path == "/api/comb":
                import contextlib
                import io

                from ..cli import main as cli_main

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    code = cli_main(["comb", str(ws.base / "project.yaml")])
                files = sorted(p.name for p in (ws.out / "comb").glob("*.dxf"))
                self._json(
                    {"code": code, "lines": buf.getvalue().splitlines(), "files": files},
                    HTTPStatus.OK if code == 0 else HTTPStatus.UNPROCESSABLE_ENTITY,
                )
            elif path == "/api/open-out":
                if not ws.out.is_dir():
                    self._json({"error": "теки out/ ще немає"}, HTTPStatus.NOT_FOUND)
                    return
                _open_folder(ws.out)
                self._json({"opened": str(ws.out)})
            elif path == "/api/save":
                written, issues = ws.save(body.get("data") or {})
                status = HTTPStatus.UNPROCESSABLE_ENTITY if issues else HTTPStatus.OK
                self._json({"written": written, "issues": issues}, status)
            elif path == "/api/validate":
                issues = validate_data(body.get("data") or {})
                self._json(
                    {
                        "issues": [
                            {"file": i.file, "path": i.path, "message": i.message} for i in issues
                        ]
                    }
                )
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    server = ThreadingHTTPServer((HOST, port), Handler)
    server.workspace = ws  # type: ignore[attr-defined]
    server.job = job  # type: ignore[attr-defined]
    return server


def serve(base: Path, port: int = 8770, open_browser: bool = True) -> int:
    import errno

    server = None
    for p in range(port, port + 20):
        try:
            server = make_server(base, p)
            break
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            # порт зайнятий (напр. уже запущений avia serve) — наступний
    if server is None:
        print(f"порти {port}–{port + 19} зайняті — вкажіть інший: --port", file=sys.stderr)
        return 2
    if server.server_address[1] != port:
        print(f"порт {port} зайнятий — беру {server.server_address[1]}")
    url = f"http://{HOST}:{server.server_address[1]}/"
    print(f"Avia: {server.workspace.base}")  # type: ignore[attr-defined]
    print(f"інтерфейс: {url}  (зупинити — Ctrl+C)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0
