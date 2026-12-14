"""Shared test setup: put code/ on the import path and provide a tiny fake OOTP export."""
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from acquire import REQUIRED_COLUMNS  # noqa: E402  (needs the path set above)


@pytest.fixture
def sample_dir():
    """The committed three-season sample league."""
    return PROJECT_ROOT / "data" / "sample"


@pytest.fixture
def make_export():
    """Return a function that writes a minimal, valid export folder for one season."""

    def _make(folder, season=2028, skip=(), drop_columns=None):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        drop_columns = drop_columns or {}
        for filename, columns in REQUIRED_COLUMNS.items():
            if filename in skip:
                continue
            frame = pd.DataFrame({column: [1, 2] for column in columns})
            if filename == "team_history_record.csv":
                frame["year"] = [season - 1, season]
            frame = frame.drop(columns=drop_columns.get(filename, []))
            frame.to_csv(folder / filename, index=False)
        return folder

    return _make
