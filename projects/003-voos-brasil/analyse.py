"""Write the hour-effect estimates with ``uv run --locked python analyse.py``."""

import hashlib
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from analysis.hour_effect import analyse_departures

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"


def main() -> None:
    """Read the two processed inputs and publish the tables and manifest."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    frames = {}
    inputs = {}
    for name in ("departures", "date_errors"):
        path = PROCESSED_DIR / f"{name}.parquet"
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            source.seek(0)
            frames[name] = pd.read_parquet(source)
        relative_path = str(path.relative_to(PROJECT_DIR))
        inputs[relative_path] = {"sha256": digest, "rows": len(frames[name])}
    tables, metadata = analyse_departures(frames["departures"], frames["date_errors"])
    row_counts = {f"{name}.parquet": len(table) for name, table in tables.items()}
    manifest = {"inputs": inputs, **metadata, "output_rows": row_counts}
    RESULTS_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RESULTS_DIR, prefix=".analysis-") as staging:
        staged = Path(staging)
        for name, table in tables.items():
            table.to_parquet(staged / f"{name}.parquet", index=False)
        manifest_path = staged / "analysis_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        for path in [*(staged / f"{name}.parquet" for name in tables), manifest_path]:
            path.replace(RESULTS_DIR / path.name)


if __name__ == "__main__":
    main()
