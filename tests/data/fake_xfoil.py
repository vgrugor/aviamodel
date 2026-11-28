#!/usr/bin/env python3
"""Підробний XFOIL для тестів: читає stdin, копіює зразкову поляру у файл PACC.

Пише прочитаний stdin у $FAKE_XFOIL_LOG (дописує), щоб тест міг перевірити команди
й кількість запусків. Якщо задано $FAKE_XFOIL_NO_OUTPUT — файл поляри не створює.
"""

import os
import shutil
import sys
from pathlib import Path

script = sys.stdin.read()
log = os.environ.get("FAKE_XFOIL_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write(script + "\n=====\n")
lines = script.splitlines()
assert any(ln.startswith("LOAD ") for ln in lines), "немає LOAD"
coords = next(ln.split(maxsplit=1)[1] for ln in lines if ln.startswith("LOAD "))
assert Path(coords).is_file(), "файл координат не існує"
if not os.environ.get("FAKE_XFOIL_NO_OUTPUT"):
    target = lines[lines.index("PACC") + 1]
    shutil.copy(Path(__file__).with_name("xfoil_polar_sample.txt"), target)
print(" XFOIL fake done")
