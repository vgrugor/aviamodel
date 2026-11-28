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
