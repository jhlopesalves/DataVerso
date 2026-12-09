"""Exercise the explicit parsers and required-column contract."""

import csv
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from pipeline.amenities import expand_amenities, parse_amenities
from pipeline.ingestion import (
    parse_bathrooms,
    parse_boolean,
    parse_price,
    read_listings,
)
from pipeline.schema import REQUIRED_COLUMNS


def test_price_parser() -> None:
    """Remove thousands separators and preserve zero and missing amounts."""
    text = pd.Series(["$1,234.50", "$0.00", "", None], dtype="string")
    assert_series_equal(
        parse_price(text), pd.Series([1234.5, 0.0, None, None], dtype="Float64")
    )


def test_boolean_parser() -> None:
    """Parse both boolean codes without imputing an absent value."""
    assert_series_equal(
        parse_boolean(pd.Series(["t", "f", None], dtype="string")),
        pd.Series([True, False, None], dtype="boolean"),
    )
    with pytest.raises(ValueError, match="Expected t or f"):
        parse_boolean(pd.Series(["unknown"], dtype="string"))


# Distinct non-missing strings in the Rio and São Paulo snapshots.
@pytest.mark.parametrize(
    ("text", "count", "kind"),
    [
        ("No bathroom", 0.0, None),
        ("Half-bath", 0.5, None),
        ("Private half-bath", 0.5, "private"),
        ("Shared half-bath", 0.5, "shared"),
        ("0 baths", 0.0, None),
        ("0 private baths", 0.0, "private"),
        ("0 shared baths", 0.0, "shared"),
        ("1 bath", 1.0, None),
        ("1 private bath", 1.0, "private"),
        ("1 shared bath", 1.0, "shared"),
        ("1.5 baths", 1.5, None),
        ("1.5 shared baths", 1.5, "shared"),
        ("2 baths", 2.0, None),
        ("2 private baths", 2.0, "private"),
        ("2 shared baths", 2.0, "shared"),
        ("2.5 baths", 2.5, None),
        ("2.5 shared baths", 2.5, "shared"),
        ("3 baths", 3.0, None),
        ("3 private baths", 3.0, "private"),
        ("3 shared baths", 3.0, "shared"),
        ("3.5 baths", 3.5, None),
        ("3.5 shared baths", 3.5, "shared"),
        ("4 baths", 4.0, None),
        ("4 private baths", 4.0, "private"),
        ("4 shared baths", 4.0, "shared"),
        ("4.5 baths", 4.5, None),
        ("4.5 shared baths", 4.5, "shared"),
        ("5 baths", 5.0, None),
        ("5 shared baths", 5.0, "shared"),
        ("5.5 baths", 5.5, None),
        ("5.5 shared baths", 5.5, "shared"),
        ("6 baths", 6.0, None),
        ("6 shared baths", 6.0, "shared"),
        ("6.5 baths", 6.5, None),
        ("7 baths", 7.0, None),
        ("7 shared baths", 7.0, "shared"),
        ("7.5 baths", 7.5, None),
        ("7.5 shared baths", 7.5, "shared"),
        ("8 baths", 8.0, None),
        ("8 shared baths", 8.0, "shared"),
        ("8.5 baths", 8.5, None),
        ("9 baths", 9.0, None),
        ("9.5 baths", 9.5, None),
        ("9.5 shared baths", 9.5, "shared"),
        ("10 baths", 10.0, None),
        ("10 shared baths", 10.0, "shared"),
        ("10.5 baths", 10.5, None),
        ("11 baths", 11.0, None),
        ("11.5 baths", 11.5, None),
        ("12 baths", 12.0, None),
        ("12.5 baths", 12.5, None),
        ("13 baths", 13.0, None),
        ("14 baths", 14.0, None),
        ("15 baths", 15.0, None),
        ("16 baths", 16.0, None),
        ("18 baths", 18.0, None),
        ("20 baths", 20.0, None),
    ],
)
def test_bathroom_parser(text: str, count: float, kind: str | None) -> None:
    """Recover the exact count and privacy of each observed form."""
    assert parse_bathrooms(text) == (count, kind)


def test_bathroom_parser_rejects_unknown_form() -> None:
    """Expose an unrecognised publisher format rather than inferring a count."""
    with pytest.raises(ValueError, match="Unrecognised bathrooms_text: '2 toilets'"):
        parse_bathrooms("2 toilets")


def test_amenity_normalisation_uses_exact_names() -> None:
    """Deduplicate within listings and merge only NFC, whitespace and case variants."""
    ids = pd.Series(["1234567890123456789", "002"], dtype="string")
    amenities = pd.Series(
        [
            parse_amenities('["Washer", "Washer", "Dishwasher", "Pool", "Pool table"]'),
            parse_amenities(
                '[" washer ", "Straße", "STRASSE", "Café", "Café", '
                r'"air fryer  oven", "air fryer oven", " air\u00a0fryer\toven "]'
            ),
        ]
    )
    table, merges = expand_amenities("rio-de-janeiro", ids, amenities)

    assert table[["listing_id", "amenity"]].values.tolist() == [
        ["1234567890123456789", "washer"],
        ["1234567890123456789", "dishwasher"],
        ["1234567890123456789", "pool"],
        ["1234567890123456789", "pool table"],
        ["002", "washer"],
        ["002", "strasse"],
        ["002", "café"],
        ["002", "air fryer oven"],
    ]
    assert merges == {"washer": 2, "strasse": 2, "café": 2, "air fryer oven": 3}


@pytest.mark.parametrize("value", ["", " \t"])
def test_contract_rejects_entirely_empty_column(tmp_path: Path, value: str) -> None:
    """Name the offending city and column for blank source data."""
    path = tmp_path / "listings.csv"
    listing = dict.fromkeys(REQUIRED_COLUMNS, "present") | {"beds": value}
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerow(listing)

    with pytest.raises(
        ValueError, match="são-paulo: required column 'beds' is entirely empty"
    ):
        read_listings(path, "são-paulo")
