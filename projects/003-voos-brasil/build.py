"""Build the departures dataset with ``uv run python build.py``."""

import json
from pathlib import Path

from pipeline.departures import calculate_delays, correct_date_errors, select_population
from pipeline.ingestion import read_vra_files
from pipeline.provenance import read_retrieval, require_study_year, verify_source_hashes
from pipeline.schema import OUTPUT_COLUMNS
from pipeline.storage import BuildManifest, write_outputs

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


def main() -> None:
    """Build and persist the analytical sample from the recorded source files."""
    retrieval = read_retrieval(RAW_DIR / "retrieval.json")
    study_year = require_study_year(retrieval)
    verify_source_hashes(RAW_DIR, retrieval)
    flights = read_vra_files(RAW_DIR, sorted(retrieval))

    departures, population_steps = select_population(flights, study_year)
    departures = calculate_delays(departures)
    departures, date_errors, date_error_summary = correct_date_errors(departures)
    departures = departures[OUTPUT_COLUMNS]

    manifest = BuildManifest(
        source_files=retrieval,
        study_year=study_year,
        population_steps=population_steps,
        date_errors=date_error_summary,
        departures=len(departures),
    )
    write_outputs(PROCESSED_DIR, departures, date_errors, manifest)

    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "source_files"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
