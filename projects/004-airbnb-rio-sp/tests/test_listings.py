"""Check the cumulative selection at each population boundary."""

import pandas as pd

from pipeline.listings import select_population


def test_population_keeps_90_nights_and_excludes_91() -> None:
    """Distinguish each exclusion and preserve the retained source row."""
    listings = pd.DataFrame(
        {
            "price_brl": pd.array([100, 100, None, 0, 100, 100], dtype="Float64"),
            "minimum_nights": pd.array([90, 91, 1, 1, 1, None], dtype="Int64"),
            "latitude": [-23.0, -23.0, -23.0, -23.0, None, -23.0],
            "longitude": [-46.0] * 6,
            "neighbourhood_cleansed": ["Centro"] * 6,
        },
        index=[20, 11, 22, 18, 17, 19],
    )
    selected, steps = select_population(listings)

    assert selected.index.tolist() == [20]
    assert steps == {
        "raw listings": 6,
        "price present and positive": 4,
        "minimum nights at most 90": 2,
        "coordinates and neighbourhood present": 1,
    }
