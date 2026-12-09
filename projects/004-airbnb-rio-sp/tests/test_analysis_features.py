"""Check exact amenity delimiters, suffix overlap and within-city prevalence."""

import pandas as pd
import pytest

from analysis.features import build_amenities, choose_family, cut_amenity


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("coffee maker: drip coffee maker", "coffee maker"),
        ("pool - outdoor", "pool"),
        ("pool \u2013 outdoor", "pool"),
        ("pool -", "pool"),
        ("room-darkening shades", "room-darkening shades"),
        ("self check-in", "self check-in"),
    ],
)
def test_amenity_cut_respects_word_boundaries(name: str, expected: str) -> None:
    """Cut details without splitting hyphenated words."""
    assert cut_amenity(name) == expected


def test_city_screen_and_suffix_overlap() -> None:
    """Accept the shortest disjoint suffix and retain a one-city family."""
    members = {
        "shared outdoor pool": {0, 1},
        "outdoor pool": {3},
        "pool": {1, 2},
        "hair dryer": {0, 4},
        "dryer": {4},
    }
    assert choose_family("shared outdoor pool", members) == ("outdoor pool", "pool")
    assert choose_family("hair dryer", members) == ("hair dryer", "dryer")
    members["pool"] = {2}
    assert choose_family("shared outdoor pool", members) == ("pool", None)

    listings = pd.DataFrame(
        [
            (city, str(row))
            for city, size in (("rio", 100), ("sp", 200))
            for row in range(size)
        ],
        columns=["city", "listing_id"],
    )
    amenities = pd.DataFrame(
        [
            ("rio", "1", "shared beach access"),
            ("rio", "3", "beach access"),
            ("sp", "20", "wifi"),
        ],
        columns=["city", "listing_id", "amenity"],
    )
    flags, decisions = build_amenities(listings, amenities)
    decisions = decisions.set_index("cut_name")
    beach = decisions.loc["shared beach access"]
    assert beach["family"] == "beach access"
    assert beach["cooccurrence_share"] == 0
    assert beach["family_share_rio"] == 0.02
    assert beach["family_share_sp"] == 0
    assert flags[beach["feature"]].sum() == 2
    assert not decisions.loc["wifi", "kept"]


def test_amenity_screen_includes_one_percent() -> None:
    """Keep a family at the threshold in one city, below it in the pooled data."""
    listings = pd.DataFrame(
        [(city, str(row)) for city in ("a", "b") for row in range(100)],
        columns=["city", "listing_id"],
    )
    amenities = pd.DataFrame(
        {"city": ["a"], "listing_id": ["0"], "amenity": ["beach access"]}
    )
    _, decisions = build_amenities(listings, amenities)
    assert decisions.iloc[0]["kept"]
    assert decisions.iloc[0]["family_share_a"] == 0.01
