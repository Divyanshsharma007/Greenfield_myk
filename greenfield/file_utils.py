"""
Safe file helpers shared by the booking storage and the vector index.

Atomic writes: we write to a temporary file in the same folder, flush it to
disk, then os.replace() it over the real file. os.replace is atomic: readers
see either the old file or the new one, never a half-written one.
"""

from __future__ import annotations

import json
import os          # os.replace (atomic rename), os.fsync (flush to disk)
import tempfile    # temporary files for atomic writes
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    """Read and parse one JSON file."""
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write bytes so the file is never left half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The temp file must be in the SAME folder: os.replace is only atomic
    # within one file system.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()              # Python buffer -> operating system
            os.fsync(f.fileno())   # operating system -> physical disk
        os.replace(tmp_name, path)  # the atomic swap
    except BaseException:
        # Something failed (even Ctrl+C): delete the temp file, keep the old
        # real file untouched, and re-raise the error.
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def write_json_atomic(path: Path, data: Any) -> None:
    """Atomic JSON write (see write_bytes_atomic)."""
    # ensure_ascii=False keeps "₹" readable instead of "₹".
    text = json.dumps(data, indent=2, ensure_ascii=False)
    write_bytes_atomic(path, text.encode("utf-8"))
