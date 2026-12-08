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

    The counts give the remaining rows after each cumulative filter.
    """
    conditions = {
        "price present and positive": listings["price_brl"].gt(0),
        f"minimum nights at most {MAX_SHORT_STAY_NIGHTS}": listings[
            "minimum_nights"
        ].le(MAX_SHORT_STAY_NIGHTS),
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
    return listings.loc[in_population], steps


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
