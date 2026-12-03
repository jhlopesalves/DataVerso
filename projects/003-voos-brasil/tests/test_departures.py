"""Check population selection, delay calculation and date-error classification."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from pipeline.departures import calculate_delays, correct_date_errors, select_population
from pipeline.ingestion import normalise_schema
from pipeline.schema import AUDIT_COLUMNS, COLUMNS, TIME_COLUMNS


def test_cumulative_population_selection_preserves_index_and_input(
    flight: dict[str, str],
) -> None:
    """Exclude one record at each filter and retain the original index label."""
    records = [
        flight,
        {**flight, "line_type": "I"},
        {**flight, "di_code": "1"},
        {**flight, "status": "CANCELADO", "actual_departure": "null"},
        {**flight, "scheduled_departure": ""},
    ]
    flights = normalise_schema(
        pd.DataFrame(
            [
                {original: row[name] for original, name in COLUMNS.items()}
                for row in records
            ],
            index=[30, 5, 17, 91, 12],
        ).replace("null", None)
    )
    original = flights.copy(deep=True)

    selected, counts = select_population(flights)

    assert counts == {
        "all rows": 5,
        "domestic passenger line (N)": 4,
        "regular flight (DI 0)": 3,
        "realised": 2,
        "scheduled departure known": 1,
    }
    assert_frame_equal(selected, original.loc[[30]])
    assert_frame_equal(flights, original)


def test_signed_delays_across_midnight_preserve_input() -> None:
    """Calculate signed delays from the full timedelta across date boundaries."""
    flights = pd.DataFrame(
        {
            "scheduled_departure": pd.to_datetime(
                [
                    "2025-01-31 23:59:30",
                    "2025-02-01 00:00:00",
                    "2025-01-31 23:59:00",
                ]
            ),
            "actual_departure": pd.to_datetime(
                [
                    "2025-02-01 00:00:00",
                    "2025-01-31 23:59:00",
                    "2025-02-02 00:01:00",
                ]
            ),
        }
    )
    original = flights.copy(deep=True)

    assert calculate_delays(flights)["delay_minutes"].tolist() == [0.5, -1.0, 1442.0]
    assert_frame_equal(flights, original)


def _departures_for_delays(
    flight: dict[str, str], delays: dict[int, float]
) -> pd.DataFrame:
    """Make dated departures at the specified delays and index labels."""
    departures = (
        pd.DataFrame(
            [flight] * len(delays), index=pd.Index(list(delays), name="record")
        )
        .astype(dict.fromkeys(TIME_COLUMNS, "datetime64[us]"))
        .assign(source_file="VRA_20251.csv")
    )
    actual = departures["scheduled_departure"] + pd.to_timedelta(
        list(delays.values()), unit="min"
    )
    return calculate_delays(departures.assign(actual_departure=actual))


@pytest.mark.parametrize(
    ("scheduled", "actual", "recorded", "residual", "gap", "classification"),
    [
        ("2025-01-20 03:20", "2025-01-19 02:45", -1475, -35, -1, "date error"),
        ("2025-01-20 08:10", "2025-01-20 20:17", 727, -713, 0, "long delay"),
        ("2025-01-20 08:10", "2025-01-21 05:16", 1266, -174, 1, "long delay"),
        ("2025-01-31 13:00", "2025-03-03 12:55", 44635, -5, 31, "date error"),
    ],
    ids=["early", "same-day-long-delay", "overnight-long-delay", "month-offset"],
)
def test_flagged_delay_classification(
    flight: dict[str, str],
    scheduled: str,
    actual: str,
    recorded: int,
    residual: int,
    gap: int,
    classification: str,
) -> None:
    """Apply the residual selectively and record the independent calendar gap."""
    flights = pd.DataFrame(
        [
            {**flight, "actual_departure": "2025-01-31 13:45"},
            {**flight, "scheduled_departure": scheduled, "actual_departure": actual},
        ],
        index=[18, 7],
    )
    departures = calculate_delays(
        flights.astype(dict.fromkeys(TIME_COLUMNS, "datetime64[us]")).assign(
            source_file="VRA_20251.csv"
        )
    )
    date_corrected = classification == "date error"

    cleaned, audit, summary = correct_date_errors(departures)

    assert summary == {
        "tolerance_minutes": 45.0,
        "corrected": int(date_corrected),
        "kept_as_recorded": int(not date_corrected),
    }
    assert cleaned["delay_minutes"].tolist() == [
        45.0,
        residual if date_corrected else recorded,
    ]
    assert cleaned["date_corrected"].tolist() == [False, date_corrected]
    assert audit.index.tolist() == [7]
    assert audit["recorded_delay_minutes"].tolist() == [recorded]
    assert audit["corrected_delay_minutes"].tolist() == [residual]
    assert audit["calendar_gap_days"].tolist() == [gap]
    assert audit["classification"].tolist() == [classification]


def test_correction_includes_tolerance_boundary_and_preserves_all_rows(
    flight: dict[str, str],
) -> None:
    """Interpolate the tolerance on magnitudes and align results by row label."""
    # The magnitudes of the two unflagged delays are 100 and 0, giving 99.
    departures = _departures_for_delays(
        flight, {18: -100, 7: 0, 51: -1539, 33: 1539, 2: 1540, 90: 1440, 12: -1540}
    )
    original = departures.copy(deep=True)

    cleaned, audit, summary = correct_date_errors(departures)

    assert summary == {
        "tolerance_minutes": 99.0,
        "corrected": 3,
        "kept_as_recorded": 2,
    }
    assert len(cleaned) == len(departures)
    assert cleaned.index.equals(original.index)
    assert cleaned["delay_minutes"].tolist() == [-100, 0, -99, 99, 1540, 0, -1540]
    assert cleaned["date_corrected"].tolist() == [
        False,
        False,
        True,
        True,
        False,
        True,
        False,
    ]
    assert audit.index.tolist() == [51, 33, 2, 90, 12]
    assert audit["days_off"].tolist() == [-1, 1, 1, 1, -1]
    assert_frame_equal(audit[AUDIT_COLUMNS], original.loc[audit.index, AUDIT_COLUMNS])
    assert_frame_equal(cleaned[TIME_COLUMNS], original[TIME_COLUMNS])
    assert_frame_equal(departures, original)


def test_half_day_ties_round_to_zero_and_leave_a_typed_empty_audit(
    flight: dict[str, str],
) -> None:
    """Keep unflagged departures unchanged and preserve the full audit schema."""
    departures = _departures_for_delays(flight, {18: -720, 7: 0, 51: 720})

    cleaned, audit, summary = correct_date_errors(departures)

    assert summary == {
        "tolerance_minutes": 720.0,
        "corrected": 0,
        "kept_as_recorded": 0,
    }
    assert_frame_equal(cleaned, departures.assign(date_corrected=False))
    empty_audit = departures.iloc[:0][AUDIT_COLUMNS].assign(
        recorded_delay_minutes=0.0,
        days_off=0.0,
        corrected_delay_minutes=0.0,
        calendar_gap_days=pd.Series(dtype="int64"),
        classification=pd.Series(dtype="str"),
    )
    assert_frame_equal(audit, empty_audit)


def test_one_and_a_half_day_ties_round_to_two(flight: dict[str, str]) -> None:
    """Round positive and negative non-zero ties to the nearest even day."""
    departures = _departures_for_delays(flight, {18: 0, 7: 2160, 51: -2160})

    _, audit, _ = correct_date_errors(departures)

    assert audit["days_off"].tolist() == [2, -2]
    assert audit["classification"].tolist() == ["long delay", "long delay"]


def test_correction_keeps_all_rows_when_no_unflagged_reference_is_available(
    flight: dict[str, str],
) -> None:
    """Leave recorded delays in place when the tolerance cannot be estimated."""
    departures = _departures_for_delays(flight, {51: 1445, 12: -1441})

    cleaned, audit, summary = correct_date_errors(departures)

    assert summary == {
        "tolerance_minutes": None,
        "corrected": 0,
        "kept_as_recorded": 2,
    }
    assert audit.index.equals(departures.index)
    assert audit["classification"].tolist() == ["long delay", "long delay"]
    assert audit["corrected_delay_minutes"].tolist() == [5.0, -1.0]
    assert_frame_equal(cleaned, departures.assign(date_corrected=False))
