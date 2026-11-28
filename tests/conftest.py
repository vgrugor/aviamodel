import shutil
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parent.parent / "examples" / "glider"


@pytest.fixture
def example_dir(tmp_path: Path) -> Path:
    """Копія прикладу планера, яку тест може псувати."""
    dst = tmp_path / "glider"
    shutil.copytree(EXAMPLE, dst, ignore=shutil.ignore_patterns("out"))
    return dst


DATA = Path(__file__).parent / "data"


@pytest.fixture(autouse=True)
def hermetic_xfoil(request, tmp_path_factory, monkeypatch):
    """Усі тести, крім позначених `xfoil`, використовують підробний XFOIL і окремий кеш."""
    if request.node.get_closest_marker("xfoil"):
        return
    import sys

    d = tmp_path_factory.mktemp("fakexfoil")
    exe = d / "xfoil"
    exe.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{DATA / 'fake_xfoil.py'}' \"$@\"\n")
    exe.chmod(0o755)
    monkeypatch.setenv("AVIA_XFOIL", str(exe))
    monkeypatch.setenv("AVIA_CACHE_DIR", str(d / "cache"))
