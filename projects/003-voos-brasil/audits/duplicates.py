"""Audit duplicates with ``uv run --group audit python -m audits.duplicates``."""

from pathlib import Path

import duckdb
import pandas as pd

from pipeline.departures import select_population
from pipeline.ingestion import read_vra_files
from pipeline.provenance import read_retrieval, require_study_year, verify_source_hashes

SQL_PATH = Path(__file__).with_suffix(".sql")
RAW_DIR = SQL_PATH.parents[1] / "data" / "raw"
REPORTS = (
    "exact_summary",
    "exact_multiplicity",
    "exact_within_file",
    "exact_examples",
    "candidate_key_coverage",
    "candidate_summary",
    "candidate_conflicts",
    "candidate_examples",
)


def audit_population(flights: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Run the same diagnostics on one population using an in-memory database."""
    with duckdb.connect() as connection:
        connection.register("flights", flights)
        connection.execute(SQL_PATH.read_text(encoding="utf-8"))
        return {name: connection.table(name).df() for name in REPORTS}


def main() -> None:
    """Print diagnostics for all source records and the selected departures."""
    retrieval = read_retrieval(RAW_DIR / "retrieval.json")
    study_year = require_study_year(retrieval)
    verify_source_hashes(RAW_DIR, retrieval)
    flights = read_vra_files(RAW_DIR, sorted(retrieval), preserve_timestamp_text=True)
    selected, _ = select_population(flights, study_year)

    for label, frame in (
        ("All source records", flights),
        ("Selected departures", selected),
    ):
        print(f"\n{label} ({len(frame):,} observations before date correction)")
        for name, report in audit_population(frame).items():
            print(f"\n{name.replace('_', ' ').capitalize()}")
            print(report.to_string(index=False) if not report.empty else "No rows")


if __name__ == "__main__":
    main()
