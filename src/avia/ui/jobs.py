"""Фонові запуски для інтерфейсу: ``avia design`` (ui/05) і ``avia airfoils`` (підбір
профілю, airfoil-search/03) окремим процесом.

Одночасно — один запуск (будь-якого виду). Вивід (stdout і stderr разом) накопичується
рядками; сторінка забирає нові рядки за номером (``since``). По завершенні — код виходу;
підсумки пишуть самі команди (``out/summary.json``, ``out/airfoils.json``).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


class Job:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state = "idle"  # idle | running | done
        self.kind = "design"  # design | airfoils
        self.lines: list[str] = []
        self.code: int | None = None
        self.started: float | None = None
        self.finished: float | None = None

    def start(self, project_yaml: Path, kind: str = "design", args: tuple[str, ...] = ()) -> bool:
        """Запустити ``avia <kind>``; False — уже йде інший запуск."""
        with self._lock:
            if self.state == "running":
                return False
            self.state, self.lines, self.code, self.kind = "running", [], None, kind
            self.started, self.finished = time.time(), None
        threading.Thread(
            target=self._run, args=(Path(project_yaml), kind, tuple(args)), daemon=True
        ).start()
        return True

    def _run(self, project_yaml: Path, kind: str, args: tuple[str, ...] = ()) -> None:
        cmd = [sys.executable, "-m", "avia.cli", kind, str(project_yaml), *args]
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        code = 1
        try:
            with subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                cwd=project_yaml.parent,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    with self._lock:
                        self.lines.append(line.rstrip("\n"))
                code = proc.wait()
        except OSError as e:
            with self._lock:
                self.lines.append(f"Помилка запуску: {e}")
        with self._lock:
            self.state, self.code, self.finished = "done", code, time.time()

    def snapshot(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            end = self.finished or time.time()
            return {
                "state": self.state,
                "kind": self.kind,
                "code": self.code,
                "lines": self.lines[since:],
                "total": len(self.lines),
                "elapsed": (end - self.started) if self.started else 0.0,
            }

    def reset(self) -> None:
        """Забути попередній запуск (новий проєкт); під час запуску — нічого."""
        with self._lock:
            if self.state != "running":
                self.state, self.lines, self.code = "idle", [], None
                self.started = self.finished = None

    def wait(self, timeout: float = 600.0) -> None:
        """Дочекатися завершення (для тестів)."""
        t0 = time.time()
        while self.state == "running" and time.time() - t0 < timeout:
            time.sleep(0.1)
