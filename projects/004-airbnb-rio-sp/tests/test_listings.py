"""Check the cumulative selection at each population boundary."""

import pandas as pd
from pandas.testing import assert_series_equal

from pipeline.ingestion import parse_listings
from pipeline.listings import select_population
from pipeline.schema import DATE_COLUMNS, REQUIRED_COLUMNS


def test_population_uses_the_calendar_only_for_missing_listing_minimums() -> None:
    """Distinguish cumulative exclusions, fallback sources and fractional nights."""
    source = pd.DataFrame(
        {
            **dict.fromkeys(REQUIRED_COLUMNS, "1"),
            **dict.fromkeys(DATE_COLUMNS, "2026-09-22"),
            "host_is_superhost": "f",
            "bathrooms_text": "1 bath",
            "amenities": "[]",
            "price": [
                "100",
                "100",
                None,
                "0",
                "100",
                "100",
                "100",
                "100",
                "100",
                "100",
            ],
            "minimum_nights": ["90", "91", "1", "1", "1", None, None, None, None, "5"],
            "minimum_nights_avg_ntm": [
                "120",
                "1",
                "1",
                "1",
                "1",
                None,
                "1",
                "120",
                "1.5",
                None,
            ],
            "latitude": ["-23.0"] * 4 + [None] + ["-23.0"] * 5,
            "longitude": "-46.0",
            "neighbourhood_cleansed": "Centro",
        },
        index=[20, 11, 22, 18, 17, 19, 30, 31, 32, 33],
        dtype="string",
    )
    listings = parse_listings(source, "rio-de-janeiro")
    selected, steps = select_population(listings)

    retained = [20, 30, 32, 33]
    assert selected.index.tolist() == retained
    assert steps == {
        "raw listings": 10,
        "price present and positive": 8,
        "minimum stay known": 7,
        "minimum stay at most 90 nights": 5,
        "coordinates and neighbourhood present": 4,
    }
    assert_series_equal(
        selected["minimum_nights_avg_ntm"],
        pd.Series(
            [120.0, 1.0, 1.5, None],
            index=retained,
            dtype="Float64",
            name="minimum_nights_avg_ntm",
        ),
    )
    assert_series_equal(
        selected["minimum_stay"],
        pd.Series(
            [90.0, 1.0, 1.5, 5.0], index=retained, dtype="Float64", name="minimum_stay"
        ),
    )
    assert selected["minimum_stay_source"].tolist() == [
        "listing",
        "calendar average",
        "calendar average",
        "listing",
    ]
