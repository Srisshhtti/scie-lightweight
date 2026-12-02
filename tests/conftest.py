import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FIXTURE_DIR = ROOT / "tests" / "fixtures" / "mini_scierc"


@pytest.fixture(scope="session")
def fixture_dir():
    """Synthetic SciERC-format data (NOT SciERC) for code tests only."""
    if not (FIXTURE_DIR / "train.json").exists():
        from tests.fixtures.make_fixture import main
        main()
    return FIXTURE_DIR
