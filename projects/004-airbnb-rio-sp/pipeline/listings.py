"""Select the listing population and check its neighbourhood names."""

import json
from pathlib import Path
from typing import TypedDict

import pandas as pd

# Lei 8.245/1991, art. 48: "contratada por prazo não superior a noventa dias".
MAX_SHORT_STAY_NIGHTS = 90


class NeighbourhoodCheck(TypedDict):
    """Coverage of source listing names by the city's GeoJSON."""

    listing_names: int
    geojson_names: int


def select_population(listings: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Keep listings with positive prices, short minimum stays and usable locations.

    Use the listing minimum when present and the calendar average otherwise.
    Return each retained stay with its source and count the cumulative filters.
    """
    listing_minimum = listings["minimum_nights"]
    minimum_stay = listing_minimum.astype("Float64").fillna(
        listings["minimum_nights_avg_ntm"]
    )
    conditions = {
        "price present and positive": listings["price_brl"].gt(0),
        "minimum stay known": minimum_stay.notna(),
        f"minimum stay at most {MAX_SHORT_STAY_NIGHTS} nights": minimum_stay.le(
            MAX_SHORT_STAY_NIGHTS
        ),
        "coordinates and neighbourhood present": listings[
            ["latitude", "longitude", "neighbourhood_cleansed"]
        ]
        .notna()
        .all(axis="columns"),
    }

    in_population = pd.Series(True, index=listings.index)
    steps = {"raw listings": len(listings)}
    for label, condition in conditions.items():
        in_population &= condition.fillna(False)
        steps[label] = int(in_population.sum())
    selected = listings.loc[in_population]
    stay_source = pd.Series("listing", index=selected.index, dtype="string").mask(
        selected["minimum_nights"].isna(), "calendar average"
    )
    return selected.assign(
        minimum_stay=minimum_stay.loc[in_population],
        minimum_stay_source=stay_source,
    ), steps


def check_neighbourhoods(
    city: str, names: pd.Series[str], geojson_path: Path
) -> NeighbourhoodCheck:
    """Require every non-null source name to match an exact GeoJSON name."""
    geojson = json.loads(geojson_path.read_text(encoding="utf-8"))
    geojson_names = {
        feature["properties"]["neighbourhood"] for feature in geojson["features"]
    }
    listing_names = set(names.dropna())
    unmatched = sorted(listing_names - geojson_names)
    if unmatched:
        raise ValueError(
            f"{city}: listing neighbourhoods absent from GeoJSON: {unmatched}"
        )
    return NeighbourhoodCheck(
        listing_names=len(listing_names), geojson_names=len(geojson_names)
    )
