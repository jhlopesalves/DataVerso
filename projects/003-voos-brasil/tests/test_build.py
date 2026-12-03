"""Verify the build's persisted data, metadata and staging behaviour."""

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

import build
from pipeline.provenance import RetrievalRecord
from pipeline.storage import BuildManifest, write_outputs

type WriteVra = Callable[[str, list[dict[str, str]]], Path]


def test_build_uses_only_manifest_files_and_preserves_output_contracts(
    tmp_path: Path,
    write_vra: WriteVra,
    flight: dict[str, str],
    retrieval_record: Callable[[Path], RetrievalRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rebuild from recorded files and check their order, schemas and counts."""
    january = write_vra("VRA_20251.csv", [flight])
    february = write_vra(
        "VRA_20252.csv",
        [
            {
                **flight,
                "flight_number": "0043",
                "actual_departure": "2025-02-01 13:05:00",
            },
            {
                **flight,
                "flight_number": "0044",
                "actual_departure": "2025-02-01 13:20:00",
            },
        ],
    )
    remaining = [write_vra(f"VRA_2025{month}.csv", []) for month in range(3, 13)]
    retrieval = {
        path.name: retrieval_record(path) for path in [february, january, *remaining]
    }
    (tmp_path / "retrieval.json").write_text(json.dumps(retrieval), encoding="utf-8")
    (tmp_path / "unrecorded.csv").write_text("bad header", encoding="utf-8")
    processed = tmp_path / "processed"
    monkeypatch.setattr(build, "RAW_DIR", tmp_path)
    monkeypatch.setattr(build, "PROCESSED_DIR", processed)

    build.main()

    departures = pd.read_parquet(processed / "departures.parquet")
    assert departures.dtypes.astype(str).to_dict() == {
        "airline": "str",
        "flight_number": "str",
        "origin": "str",
        "destination": "str",
        "scheduled_departure": "datetime64[us]",
        "actual_departure": "datetime64[us]",
        "scheduled_arrival": "datetime64[us]",
        "actual_arrival": "datetime64[us]",
        "delay_minutes": "float64",
        "recorded_delay_minutes": "float64",
        "date_corrected": "bool",
        "source_file": "str",
    }
    assert departures.columns.tolist() == [
        "airline",
        "flight_number",
        "origin",
        "destination",
        "scheduled_departure",
        "actual_departure",
        "scheduled_arrival",
        "actual_arrival",
        "delay_minutes",
        "recorded_delay_minutes",
        "date_corrected",
        "source_file",
    ]
    assert departures["flight_number"].tolist() == ["0042", "0043", "0044"]
    assert departures["source_file"].tolist() == [
        january.name,
        february.name,
        february.name,
    ]
    assert departures["delay_minutes"].tolist() == [5.0, 5.0, 1460.0]
    assert departures["recorded_delay_minutes"].tolist() == [5.0, 1445.0, 1460.0]
    assert departures["date_corrected"].tolist() == [False, True, False]
    assert departures.loc[1, "actual_departure"] == pd.Timestamp("2025-02-01 13:05:00")

    errors = pd.read_parquet(processed / "date_errors.parquet")
    assert errors.columns.tolist() == [
        "airline",
        "flight_number",
        "origin",
        "destination",
        "scheduled_departure",
        "actual_departure",
        "scheduled_arrival",
        "actual_arrival",
        "source_file",
        "recorded_delay_minutes",
        "days_off",
        "candidate_delay_minutes",
        "calendar_gap_days",
        "classification",
    ]
    assert errors["flight_number"].tolist() == ["0043", "0044"]
    assert errors["calendar_gap_days"].tolist() == [1, 1]
    assert errors["classification"].tolist() == [
        "suspected date error",
        "kept as recorded",
    ]
    manifest_path = processed / "manifest.json"
    manifest = manifest_path.read_text(encoding="utf-8")
    assert json.loads(manifest) == {
        "source_files": retrieval,
        "study_year": 2025,
        "population_steps": {
            "all rows": 3,
            "domestic passenger line (N)": 3,
            "regular flight (DI 0)": 3,
            "realised": 3,
            "scheduled departure known": 3,
            "scheduled in 2025": 3,
        },
        "date_errors": {
            "tolerance_minutes": 5.0,
            "corrected": 1,
            "kept_as_recorded": 1,
        },
        "departures": 3,
    }

    build.main()
    assert manifest_path.read_text(encoding="utf-8") == manifest


def test_build_requires_all_months(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report the missing month before opening any of the source CSVs."""
    retrieval: dict[str, dict[str, str]] = {
        f"VRA_2025{month}.csv": {} for month in range(1, 12)
    }
    (tmp_path / "retrieval.json").write_text(json.dumps(retrieval), encoding="utf-8")
    monkeypatch.setattr(build, "RAW_DIR", tmp_path)

    with pytest.raises(ValueError, match=r"Missing months by year: 2025: \[12\]"):
        build.main()


def test_staging_failure_preserves_existing_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the previous output set if the second Parquet write fails."""
    manifest = BuildManifest(
        source_files={},
        study_year=2025,
        population_steps={"all rows": 1},
        departures=1,
        date_errors={
            "tolerance_minutes": 0.0,
            "corrected": 0,
            "kept_as_recorded": 0,
        },
    )
    frame = pd.DataFrame({"flight_number": ["0042"]})
    write_outputs(tmp_path, frame, frame.iloc[:0], manifest)
    previous = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    write_parquet = pd.DataFrame.to_parquet

    def fail_second_write(frame: pd.DataFrame, path: Path, *, index: bool) -> None:
        if path.name == "date_errors.parquet":
            raise OSError("simulated write error")
        write_parquet(frame, path, index=index)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fail_second_write)
    with pytest.raises(OSError, match="simulated write error"):
        write_outputs(tmp_path, frame, frame, manifest)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == previous
