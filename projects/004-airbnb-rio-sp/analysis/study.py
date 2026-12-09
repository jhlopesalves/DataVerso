"""Paths, split settings and provenance shared by the analysis stages."""

import hashlib
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
CACHE_DIR = PROJECT_DIR / "data" / "cache" / "analysis"
KEYS = ["city", "listing_id"]
RUNGS = {1: "listing", 2: "host", 3: "neighbourhood", 4: "city"}
GROUPS = {2: "host_id", 3: "neighbourhood_cleansed"}
SEEDS = (11, 22, 33)
FOLDS = 5

# These are physical execution settings. The learner parameters live in models.py.
LIGHTGBM_THREADS = 2
BLAS_THREADS = 2


def file_sha256(path: Path) -> str:
    """Hash one input without reading it all into memory."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_manifest(path: Path, contents: dict[str, object]) -> None:
    """Write deterministic UTF-8 provenance."""
    path.write_text(
        json.dumps(contents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
