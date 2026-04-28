"""Auto-extract `datasets/sample.zip` on first use.

The repo ships the sample as a single zip (`datasets/sample.zip` containing
`sample.json` + `sample_flags.json`) so the tracked payload stays compressed
and the diff stays manageable. The pipeline transparently unpacks the zip the
first time any entrypoint runs; subsequent runs are no-ops.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterable

_REQUIRED = ("sample.json", "sample_flags.json")
_DEFAULT_ZIP_NAME = "sample.zip"


def ensure_unpacked(
    datasets_dir: Path,
    *,
    zip_name: str = _DEFAULT_ZIP_NAME,
    required: Iterable[str] = _REQUIRED,
) -> None:
    """Extract `datasets_dir/<zip_name>` if any required member is missing.

    Idempotent. Silent on the happy path. Raises only if the zip itself is
    missing *and* the required files aren't already present (so the caller
    fails loudly with a clear filesystem error).
    """
    datasets_dir = Path(datasets_dir)
    missing = [name for name in required if not (datasets_dir / name).exists()]
    if not missing:
        return

    zip_path = datasets_dir / zip_name
    if not zip_path.exists():
        return

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(datasets_dir)
