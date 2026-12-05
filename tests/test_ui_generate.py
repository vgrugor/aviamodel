"""«Згенерувати» і результати (задача ui/05)."""

import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from avia.cli import main
from avia.ui import make_server

ROOT = Path(__file__).parent.parent


def copy(tmp_path, name, as_name=None):
    dst = tmp_path / (as_name or name)
    shutil.copytree(ROOT / "examples" / name, dst, ignore=shutil.ignore_patterns("out"))
    return dst


@pytest.fixture
def served(tmp_path):
    base = copy(tmp_path, "foam800")
    srv = make_server(base, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        method="POST" if data else "GET",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
            return r.status, (
                json.loads(body) if r.headers.get_content_type() == "application/json" else body
            )
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw or b"{}")
        except ValueError:
            return e.code, raw


def test_generate_matches_cli(served, tmp_path):
    srv, base = served
    data = call(base + "/api/project")[1]["data"]
    code, body = call(base + "/api/generate", {"data": data})
    assert code == 200 and body["started"]
    srv.job.wait()
    snap = call(base + "/api/job")[1]
    assert snap["state"] == "done" and snap["code"] in (0, 3)
    assert any(line.startswith("Проєкт:") for line in snap["lines"])
    ui_out = srv.workspace.out
    summary = json.loads((ui_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["exit"] == snap["code"] and summary["criteria"]

    cli = copy(tmp_path, "foam800", "cli")
    main(["design", str(cli / "project.yaml")])
    for rel in ("bom.csv",):
        assert (ui_out / rel).read_bytes() == (cli / "out" / rel).read_bytes()
    assert sorted(p.name for p in (ui_out / "sheets").glob("*.dxf")) == sorted(
        p.name for p in (cli / "out" / "sheets").glob("*.dxf")
    )
    assert json.loads((cli / "out/summary.json").read_text())["criteria"] == summary["criteria"]

    project = call(base + "/api/project")[1]
    assert {"report.html", "viewer.html", "summary.json", "parts.json"} <= set(project["outputs"])
    parts = call(base + "/out/parts.json")[1]
    assert parts["parts"] and set(parts["assemblies"]) == {"wing", "fuselage", "tail"}
    name = project["sheets"][0]
    code, svg = call(base + f"/api/sheet/{name}.svg")
    assert code == 200 and svg.startswith(b"<svg") and b"<path" in svg


def test_second_run_is_rejected_while_running(served):
    srv, base = served
    data = call(base + "/api/project")[1]["data"]
    assert call(base + "/api/generate", {"data": data})[0] == 200
    code, body = call(base + "/api/generate", {"data": data})
    assert code == 409 and "вже йде" in body["error"]
    srv.job.wait()


def test_invalid_data_does_not_start(served):
    srv, base = served
    data = call(base + "/api/project")[1]["data"]
    data["project"]["span"] = 900
    code, body = call(base + "/api/generate", {"data": data})
    assert code == 422 and any("розмах" in i["message"] for i in body["issues"])
    assert srv.job.state == "idle"


def test_sheet_svg_rejects_paths(served):
    _, base = served
    assert call(base + "/api/sheet/..%2fproject.yaml.svg")[0] == 404
    assert call(base + "/api/sheet/missing.dxf.svg")[0] == 404


def _geometry(path):
    import ezdxf

    return [
        (e.dxf.layer, [tuple(round(c, 4) for c in p) for p in e.get_points("xy")])
        for e in ezdxf.readfile(path).modelspace()
    ]


def test_comb_from_ui_matches_cli(served, tmp_path):
    srv, base = served
    code, body = call(base + "/api/comb", {})
    assert code == 200 and body["code"] == 0
    # гребінки + пробний набір згину обшивки (крило з XPS)
    assert body["files"] == [
        "bend-frame-xps-4.5.dxf",
        "bend-skin-xps-3.dxf",
        "comb-xps-3.dxf",
        "comb-xps-4.5.dxf",
    ]
    cli = copy(tmp_path, "foam800", "cli")
    assert main(["comb", str(cli / "project.yaml")]) == 0
    for name in body["files"]:
        # DXF з часом створення й GUID у заголовку — порівнюємо геометрію
        assert _geometry(srv.workspace.out / "comb" / name) == _geometry(cli / "out/comb" / name)
    assert call(base + "/api/project")[1]["combs"] == body["files"]
    code, svg = call(base + "/api/comb/comb-xps-3.dxf.svg")
    assert code == 200 and b"<path" in svg
    # ескіз гребінки — по деталях, а не по всій зоні листа
    vb = [float(v) for v in svg.split(b'viewBox="')[1].split(b'"')[0].split()]
    assert vb[2] < 300


def test_survey_from_ui(served):
    srv, base = served
    data = call(base + "/api/project")[1]["data"]
    code, body = call(base + "/api/survey", {"data": data, "only": ["e214", "../evil"]})
    assert code == 200 and body["started"]
    assert call(base + "/api/generate", {"data": data})[0] == 409  # один запуск
    srv.job.wait()
    snap = call(base + "/api/job")[1]
    assert snap["kind"] == "airfoils" and snap["code"] == 0
    assert any("профіль 2/2: e214" in line for line in snap["lines"]), snap["lines"]
    project = call(base + "/api/project")[1]
    assert "airfoils.json" in project["outputs"]
    rows = call(base + "/out/airfoils.json")[1]["rows"]
    assert {r["airfoil"] for r in rows} == {"naca2412", "e214"}
