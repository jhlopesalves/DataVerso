"""Check population and delays, including regressions of the provisional rule."""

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


def test_provisional_correction_quantile_boundaries_and_index_alignment(
    flight: dict[str, str],
) -> None:
    # The two ordinary delays give exact interpolated bounds of 0.0625 and
    # 124.9375. Quarter-second multiples also survive subtraction of a day.
    """Preserve inclusive provisional bounds and align results by row label."""
    delays = [0.0, 125.0, 1440.0625, 1564.9375, 1440.0, -1315.0]
    indices = [18, 7, 51, 33, 2, 90]
    departures = pd.DataFrame(
        [
            {**flight, "source_file": "VRA_20251.csv", "delay_minutes": delay}
            for delay in delays
        ],
        index=indices,
    )
    original = departures.copy(deep=True)

    cleaned, audit, summary = correct_date_errors(departures)

    assert summary == {
        "ordinary_range_minutes": [0.0625, 124.9375],
        "corrected": 2,
        "dropped": 2,
    }
    assert cleaned.index.tolist() == [18, 7, 51, 33]
    assert cleaned["delay_minutes"].tolist() == [0.0, 125.0, 0.0625, 124.9375]
    assert cleaned["date_corrected"].tolist() == [False, False, True, True]
    assert audit.index.tolist() == [51, 33, 2, 90]
    assert audit["recorded_delay_minutes"].tolist() == delays[2:]
    assert audit["days_off"].tolist() == [1.0, 1.0, 1.0, -1.0]
    assert audit["corrected_delay_minutes"].tolist() == [0.0625, 124.9375, 0.0, 125.0]
    assert audit["kept"].tolist() == [True, True, False, False]
    assert_frame_equal(
        audit[["scheduled_departure", "actual_departure"]],
        original.loc[audit.index, ["scheduled_departure", "actual_departure"]],
    )
    assert_frame_equal(departures, original)


@pytest.mark.parametrize(
    ("delay", "day"), [(720.0, 0), (-720.0, 0), (2160.0, 2), (-2160.0, -2)]
)
def test_provisional_correction_rounds_half_days_to_even(
    flight: dict[str, str],
    delay: float,
    day: int,
) -> None:
    """Record the provisional rule at positive and negative half-day ties."""
    departures = pd.DataFrame(
        [
            {**flight, "source_file": "VRA_20251.csv", "delay_minutes": value}
            for value in [0.0, delay]
        ],
        index=pd.Index([18, 7], name="record"),
    ).astype(dict.fromkeys(TIME_COLUMNS, "datetime64[us]"))

    cleaned, audit, summary = correct_date_errors(departures)

    if day == 0:
        assert summary["corrected"] == summary["dropped"] == 0
        assert not cleaned["date_corrected"].any()
        assert cleaned["delay_minutes"].tolist() == [0.0, delay]
        expected_audit = departures.iloc[:0][AUDIT_COLUMNS].assign(
            recorded_delay_minutes=0.0,
            days_off=0.0,
            corrected_delay_minutes=0.0,
            kept=False,
        )
        assert_frame_equal(audit, expected_audit)
    else:
        assert audit["days_off"].tolist() == [day]
        assert audit["kept"].tolist() == [False]
        assert cleaned["delay_minutes"].tolist() == [0.0]


def test_correction_returns_empty_departures_when_every_row_is_excluded(
    flight: dict[str, str],
) -> None:
    """Keep an empty departure schema when the provisional rule excludes all rows."""
    departures = pd.DataFrame(
        [
            {**flight, "source_file": "VRA_20251.csv", "delay_minutes": delay}
            for delay in [1445.0, -1441.0]
        ],
        index=pd.Index([51, 12], name="record"),
    ).astype(dict.fromkeys(TIME_COLUMNS, "datetime64[us]"))

    cleaned, audit, summary = correct_date_errors(departures)

    assert summary["dropped"] == 2
    assert summary["corrected"] == 0
    assert audit.index.equals(departures.index)
    assert audit["kept"].tolist() == [False, False]
    assert audit["corrected_delay_minutes"].tolist() == [5.0, -1.0]
    assert_frame_equal(cleaned, departures.iloc[:0].assign(date_corrected=False))
