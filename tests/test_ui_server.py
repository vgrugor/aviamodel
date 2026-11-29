"""``avia serve``: сервер і каркас сторінки (задача ui/02)."""

import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from avia.ui import make_server

ROOT = Path(__file__).parent.parent


@pytest.fixture
def server(tmp_path):
    dst = tmp_path / "free800"
    shutil.copytree(ROOT / "examples/free800", dst, ignore=shutil.ignore_patterns("out"))
    (dst / "out" / "sheets").mkdir(parents=True)
    (dst / "out" / "report.html").write_text("<p>звіт</p>", encoding="utf-8")
    (dst / "out" / "sheets" / "xps-3-01a.dxf").write_text("0\nEOF\n")
    (tmp_path / "secret.txt").write_text("не віддавати")
    srv = make_server(dst, 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def status(url):
    try:
        return get(url)[0]
    except urllib.error.HTTPError as e:
        return e.code


def test_listens_on_localhost_only(server):
    srv, _ = server
    assert srv.server_address[0] == "127.0.0.1"


def test_page_and_project_api(server):
    _, base = server
    code, ctype, body = get(base + "/")
    assert code == 200 and "text/html" in ctype and "Avia" in body.decode()
    code, _, body = get(base + "/api/project")
    data = json.loads(body)
    assert data["name"] == "Планер 800 XPS, вільний політ"
    assert data["valid"] and data["issues"] == []
    assert data["data"]["project"]["layout"]["control"] == "none"
    assert data["files"]["materials"] == "materials.yaml"
    assert data["outputs"] == ["report.html"] and data["sheets"] == ["xps-3-01a.dxf"]


def test_schema_api(server):
    _, base = server
    data = json.loads(get(base + "/api/schema")[2])
    assert set(data) >= {"project", "materials", "settings"}


def test_out_files_and_no_escape(server):
    _, base = server
    code, ctype, body = get(base + "/out/report.html")
    assert code == 200 and "text/html" in ctype and "звіт" in body.decode()
    assert status(base + "/out/sheets/xps-3-01a.dxf") == 200
    for bad in (
        "/out/../project.yaml",
        "/out/%2e%2e/project.yaml",
        "/out/..%2f..%2fsecret.txt",
        "/out//etc/passwd",
        "/out/missing.html",
        "/nothing",
    ):
        assert status(base + bad) == 404, bad


def test_invalid_project_reports_issues(server):
    srv, base = server
    p = srv.workspace.base / "project.yaml"
    p.write_text(p.read_text(encoding="utf-8").replace("span: 800", "span: 900"), encoding="utf-8")
    data = json.loads(get(base + "/api/project")[2])
    assert not data["valid"] and any("розмах" in i["message"] for i in data["issues"])


def post(url, payload, origin=None):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json", **({"Origin": origin} if origin else {})},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None


def test_validate_api_reports_field_paths(server):
    srv, base = server
    data = json.loads(get(base + "/api/project")[2])["data"]
    code, body = post(base + "/api/validate", {"data": data})
    assert code == 200 and body["issues"] == []
    data["project"]["wing"]["root_chord"] = -5
    data["materials"]["materials"][0]["density"] = 0
    code, body = post(base + "/api/validate", {"data": data})
    found = {(i["file"], i["path"]) for i in body["issues"]}
    assert ("project", "wing.root_chord") in found
    assert ("materials", "materials[0].density") in found
    # файли на диску не змінено — перевірка без запису
    assert json.loads(get(base + "/api/project")[2])["data"]["project"]["wing"]["root_chord"] == 120


def test_validate_cross_rule_and_settings(server):
    _, base = server
    data = json.loads(get(base + "/api/project")[2])["data"]
    data["project"]["span"] = 900
    data["settings"] = {"wing": {"rib_pitch_max": -1}}
    issues = post(base + "/api/validate", {"data": data})[1]["issues"]
    assert any("розмах" in i["message"] for i in issues)
    assert any(i["file"] == "settings" and i["path"] == "wing.rib_pitch_max" for i in issues)


def test_post_from_other_site_is_forbidden(server):
    srv, base = server
    port = srv.server_address[1]
    assert post(base + "/api/validate", {"data": {}}, origin="https://evil.example")[0] == 403
    assert post(base + "/api/validate", {"data": {}}, origin=f"http://localhost:{port}")[0] == 200


def test_serve_picks_next_port_when_busy(tmp_path, monkeypatch, capsys):
    from avia.ui import server as srv_mod

    dst = tmp_path / "p"
    shutil.copytree(ROOT / "examples/free800", dst, ignore=shutil.ignore_patterns("out"))
    busy = make_server(dst, 0)
    port = busy.server_address[1]
    started = {}

    def fake_forever(self, *a, **k):
        started["port"] = self.server_address[1]
        raise KeyboardInterrupt

    monkeypatch.setattr(srv_mod.ThreadingHTTPServer, "serve_forever", fake_forever)
    try:
        assert srv_mod.serve(dst, port, open_browser=False) == 0
    finally:
        busy.server_close()
    assert started["port"] != port
    assert f"порт {port} зайнятий" in capsys.readouterr().out
