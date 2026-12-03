"""Construct the deterministic manifest and publish processed outputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import pandas as pd

from pipeline.departures import DateErrorSummary
from pipeline.provenance import Retrieval


class BuildManifest(TypedDict):
    """Provenance, cumulative population counts and correction totals."""

    source_files: Retrieval
    study_year: int
    population_steps: dict[str, int]
    date_errors: DateErrorSummary
    departures: int


def write_outputs(
    output_dir: Path,
    departures: pd.DataFrame,
    date_errors: pd.DataFrame,
    manifest: BuildManifest,
) -> None:
    """Stage all files, then replace each destination with the manifest last."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".build-") as staging:
        staged = Path(staging)
        departures.to_parquet(staged / "departures.parquet", index=False)
        date_errors.to_parquet(staged / "date_errors.parquet", index=False)
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        for file_name in ("departures.parquet", "date_errors.parquet", "manifest.json"):
            (staged / file_name).replace(output_dir / file_name)
