"""Exercise manifest integrity, source schemas and flight data contracts."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pipeline.ingestion import normalise_schema, read_vra_files
from pipeline.provenance import RetrievalRecord, verify_source_hashes
from pipeline.schema import COLUMNS, TIME_COLUMNS

type WriteVra = Callable[[str, list[dict[str, str]]], Path]


def test_source_hash_excludes_only_the_anac_metadata_line(
    tmp_path: Path,
    write_vra: WriteVra,
    flight: dict[str, str],
    retrieval_record: Callable[[Path], RetrievalRecord],
) -> None:
    """Accept a metadata date change and reject an altered flight record."""
    path = write_vra("VRA_20251.csv", [flight])
    retrieval = {path.name: retrieval_record(path)}
    verify_source_hashes(tmp_path, retrieval)

    _, body = path.read_bytes().split(b"\n", maxsplit=1)
    path.write_bytes(b"Atualizado em: 2025-02-02\r\n" + body)
    verify_source_hashes(tmp_path, retrieval)

    path.write_bytes(path.read_bytes().replace(b'"0042"', b'"0043"'))
    with pytest.raises(ValueError, match=r"Source hash mismatch: VRA_20251\.csv"):
        verify_source_hashes(tmp_path, retrieval)


@pytest.mark.parametrize(
    "malformed_header",
    [
        list(COLUMNS)[1:],
        list(reversed(COLUMNS)),
        [next(iter(COLUMNS))] * len(COLUMNS),
    ],
    ids=["missing-column", "different-order", "duplicate-columns"],
)
def test_bad_header_in_second_file_fails_before_concatenation(
    tmp_path: Path,
    write_vra: WriteVra,
    flight: dict[str, str],
    malformed_header: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject the second file's header before any concatenation takes place."""
    valid = write_vra("VRA_20251.csv", [flight])
    bad = tmp_path / "VRA_20252.csv"
    bad.write_text("metadata\n" + ";".join(malformed_header) + "\n", encoding="utf-8")

    def forbid_concatenation() -> None:
        pytest.fail("Concatenation ran before source validation")

    monkeypatch.setattr(pd, "concat", lambda *_args, **_kwargs: forbid_concatenation())
    with pytest.raises(ValueError, match=r"^VRA_20252\.csv: Unexpected VRA header"):
        read_vra_files(tmp_path, [valid.name, bad.name])


def test_empty_source_and_extra_fields_report_the_file(
    tmp_path: Path, write_vra: WriteVra, flight: dict[str, str]
) -> None:
    """Report the filename for a missing header or an inferred index."""
    path = tmp_path / "empty.csv"
    path.write_text("metadata\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"empty\.csv: No columns"):
        read_vra_files(tmp_path, [path.name])

    path = write_vra("too_wide.csv", [flight])
    path.write_bytes(path.read_bytes().removesuffix(b"\r\n") + b";extra\r\n")
    with pytest.raises(ValueError, match=r"too_wide\.csv: Unexpected VRA row width"):
        read_vra_files(tmp_path, [path.name])


def test_literal_identifiers_missing_markers_and_microseconds(
    tmp_path: Path, write_vra: WriteVra, flight: dict[str, str]
) -> None:
    """Preserve leading zeros, literal markers and microsecond precision."""
    timestamp = "2025-01-31 13:05:00.123456"
    path = write_vra(
        "VRA_20251.csv",
        [
            {**flight, "actual_departure": timestamp},
            {
                **flight,
                "justification_code": "null",
                "scheduled_arrival": "",
                "status": "CANCELADO",
                "actual_departure": "null",
                "actual_arrival": "null",
            },
            {**flight, "justification_code": ""},
            {**flight, "justification_code": "NA"},
        ],
    )
    result = read_vra_files(tmp_path, [path.name], preserve_timestamp_text=True)
    assert result["flight_number"].tolist() == ["0042"] * 4
    assert result.loc[0, "justification_code"] == "N/A"
    assert result["justification_code"].isna().iloc[1]
    assert result["justification_code"].iloc[2:].tolist() == ["", "NA"]
    assert result.loc[0, "actual_departure"] == pd.Timestamp(timestamp)
    assert result.loc[0, "source_actual_departure"] == timestamp
    assert result["actual_departure"].isna().iloc[1]
    assert result["scheduled_arrival"].isna().iloc[1]
    assert result[TIME_COLUMNS].dtypes.astype(str).tolist() == ["datetime64[us]"] * 4
    assert result["source_file"].tolist() == [path.name] * 4


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        (
            {"scheduled_arrival": "2025-02-30 16:00:00"},
            "Invalid timestamp in scheduled_arrival",
        ),
        ({"status": "UNKNOWN"}, "Unexpected flight statuses"),
        (
            {"status": "CANCELADO"},
            "Cancellation status and missing actual departure disagree",
        ),
        (
            {"actual_departure": "null"},
            "Cancellation status and missing actual departure disagree",
        ),
    ],
)
def test_bad_flight_data_identifies_source_before_concatenation(
    tmp_path: Path,
    write_vra: WriteVra,
    flight: dict[str, str],
    change: dict[str, str],
    diagnostic: str,
) -> None:
    """Attribute status and timestamp violations to the offending source."""
    good = write_vra("VRA_20251.csv", [flight])
    bad = write_vra("VRA_20252.csv", [{**flight, **change}])
    with pytest.raises(ValueError, match=rf"^VRA_20252\.csv: {diagnostic}"):
        read_vra_files(tmp_path, [good.name, bad.name])


def test_normalise_schema_preserves_input(flight: dict[str, str]) -> None:
    """Keep the caller's raw columns and timestamp strings intact."""
    source = pd.DataFrame(
        [{original: flight[name] for original, name in COLUMNS.items()}]
    )
    original = source.copy(deep=True)
    normalise_schema(source)
    assert_frame_equal(source, original)
