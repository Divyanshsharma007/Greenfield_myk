"""Shared pytest fixtures.

pytest loads this file automatically before any test file in this folder.

Every test runs against a fresh temporary copy of the data folder, so tests
never touch the real data/bookings.json, data/slots.json or the FAISS index.
"""

import sys
from datetime import datetime
from pathlib import Path

import pytest

# tests/ is one level below the project root, where the `greenfield` package lives.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # so `import greenfield` works

from greenfield.booking import storage  # noqa: E402

# A fixed "current time" before the published schedule (Jan 2027).
# Tests pass it as `now=` so results don't depend on the day the tests are run.
NOW = datetime(2026, 12, 12, 10, 0)


@pytest.fixture(autouse=True)
def temp_data_dir(tmp_path, monkeypatch):
    """Point the storage module at an empty temp folder; it copies starter slots there."""
    # autouse=True: this runs for EVERY test automatically.
    # tmp_path: a new empty folder per test, created and cleaned up by pytest.
    # monkeypatch: changes storage.DATA_DIR for this test only, then restores it.
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    storage.ensure_data_files()
    return tmp_path
