"""Check duplicate-audit counts and missing-vs-present conflict detection."""

from collections.abc import Callable
from pathlib import Path

import pytest

from pipeline.ingestion import read_vra_files

type WriteVra = Callable[[str, list[dict[str, str]]], Path]


def test_duckdb_duplicate_audit_distinguishes_records_and_keys(
    tmp_path: Path,
    write_vra: WriteVra,
    flight: dict[str, str],
) -> None:
    """Count exact repeats, timestamp variants and missing-value conflicts."""
    pytest.importorskip("duckdb")
    from audits.duplicates import audit_population

    conflict = {**flight, "flight_number": "0043"}
    text_variant = {**flight, "flight_number": "0044"}
    incomplete = {**flight, "scheduled_departure": "null", "origin": ""}
    first = write_vra(
        "VRA_20251.csv", [flight, flight, conflict, text_variant, incomplete]
    )
    second = write_vra(
        "VRA_20252.csv",
        [
            flight,
            {
                **conflict,
                "status": "CANCELADO",
                "actual_departure": "null",
                "actual_arrival": "null",
                "justification_code": "null",
            },
            {**text_variant, "scheduled_departure": "2025-01-31T13:00:00"},
            incomplete,
        ],
    )

    flights = read_vra_files(
        tmp_path, [first.name, second.name], preserve_timestamp_text=True
    )
    tables = audit_population(flights)

    metric_columns = ["duplicate_groups", "observations", "excess_observations"]
    assert tables["exact_summary"][["scope", *metric_columns]].values.tolist() == [
        ["All exact groups", 2, 5, 3],
        ["Across source files", 2, 5, 3],
    ]
    assert tables["exact_multiplicity"].values.tolist() == [[2, 1], [3, 1]]
    assert tables["exact_within_file"].values.tolist() == [[first.name, 1, 2, 1]]
    coverage = tables["candidate_key_coverage"].iloc[0]
    assert coverage[
        ["incomplete_keys", "missing_origin", "missing_scheduled_departure"]
    ].to_numpy().tolist() == [2, 2, 2]
    assert tables["candidate_summary"][
        ["description", *metric_columns]
    ].values.tolist() == [
        ["Conflicting values", 1, 2, 1],
        ["Timestamp text variants only", 1, 2, 1],
        ["Identical parsed records", 1, 3, 2],
    ]
    assert tables["candidate_conflicts"].iloc[0].to_dict() == {
        "actual_departure": 1,
        "scheduled_arrival": 0,
        "actual_arrival": 1,
        "status": 1,
        "di_code": 0,
        "line_type": 0,
        "justification_code": 1,
    }
    examples = tables["candidate_examples"]
    assert examples["flight_number"].tolist() == ["0043", "0043"]
    assert [list(files) for files in examples["source_files"]] == [
        [first.name],
        [second.name],
    ]
