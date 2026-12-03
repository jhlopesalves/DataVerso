"""Write the hour-effect estimates with ``uv run --locked python analyse.py``."""

import json
import logging
from pathlib import Path

import pandas as pd

from analysis.hour_effect import analyse_departures

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"


def main() -> None:
    """Read the two processed inputs and publish the tables and manifest."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    departures = pd.read_parquet(PROCESSED_DIR / "departures.parquet")
    date_errors = pd.read_parquet(PROCESSED_DIR / "date_errors.parquet")
    tables, metadata = analyse_departures(departures, date_errors)
    row_counts = {f"{name}.parquet": len(table) for name, table in tables.items()}
    manifest = {**metadata, "output_rows": row_counts}
    RESULTS_DIR.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(RESULTS_DIR / f"{name}.parquet", index=False)
    (RESULTS_DIR / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
