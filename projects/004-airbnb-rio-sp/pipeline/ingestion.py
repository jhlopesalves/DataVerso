"""Read and explicitly type the detailed Inside Airbnb listing fields."""

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from pipeline.amenities import parse_amenities
from pipeline.schema import (
    COUNT_COLUMNS,
    DATE_COLUMNS,
    DATE_DTYPE,
    FLOAT_COLUMNS,
    REQUIRED_COLUMNS,
)

# The source uses numeric baths, named half-baths and an explicit zero form.
NUMBERED_BATHS = re.compile(
    r"(?P<count>(?:0|[1-9][0-9]*)(?:\.5)?) "
    r"(?:(?P<kind>private|shared) )?(?P<unit>baths?)"
)
NAMED_BATHS: dict[str, tuple[float, str | None]] = {
    "No bathroom": (0.0, None),
    "Half-bath": (0.5, None),
    "Private half-bath": (0.5, "private"),
    "Shared half-bath": (0.5, "shared"),
}


def parse_price(text: pd.Series[str]) -> pd.Series[float]:
    """Parse the export's currency-formatted amounts as nullable BRL values."""
    amount = text.str.replace("$", "", regex=False).str.replace(",", "", regex=False)
    return pd.to_numeric(amount.mask(amount.eq(""))).astype("Float64")


def parse_boolean(text: pd.Series[str]) -> pd.Series[bool]:
    """Convert source t/f values and retain missing values."""
    values = {"t": True, "f": False}
    unexpected = sorted(set(text.dropna()) - values.keys())
    if unexpected:
        raise ValueError(f"Expected t or f, got {unexpected}")
    return text.map(values).astype("boolean")


def parse_bathrooms(text: str) -> tuple[float, str | None]:
    """Parse an observed bath form, leaving privacy missing when unspecified."""
    if text in NAMED_BATHS:
        return NAMED_BATHS[text]
    match = NUMBERED_BATHS.fullmatch(text)
    if match is not None:
        count = float(match["count"])
        if (count == 1.0) == (match["unit"] == "bath"):
            return count, match["kind"]
    raise ValueError(f"Unrecognised bathrooms_text: {text!r}")


def read_listings(path: Path, city: str) -> pd.DataFrame:
    """Read all fields as text, then keep and validate the contract columns."""
    try:
        source = pd.read_csv(
            path, dtype="string", keep_default_na=False, na_values=[""]
        )
    except pd.errors.EmptyDataError as error:
        raise ValueError(
            f"{city}: missing required column 'id' in empty CSV"
        ) from error

    for column in REQUIRED_COLUMNS:
        if column not in source:
            raise ValueError(f"{city}: missing required column {column!r}")

    # Treat whitespace-only cells as absent without changing non-empty text.
    source = source[REQUIRED_COLUMNS].replace(r"^\s*$", pd.NA, regex=True)
    for column in REQUIRED_COLUMNS:
        if source[column].isna().all():
            raise ValueError(f"{city}: required column {column!r} is entirely empty")

    for column in ("id", "host_id"):
        if source[column].isna().any():
            raise ValueError(f"{city}: missing {column} in listing rows")
    duplicates = source.loc[source["id"].duplicated(keep=False), "id"].unique()
    if len(duplicates):
        raise ValueError(f"{city}: duplicate listing ids: {duplicates.tolist()}")

    return source


def _parse_dates(text: pd.Series[str]) -> pd.Series:
    """Use calendar days in Parquet and preserve missing dates."""
    return pd.to_datetime(text, format="%Y-%m-%d").astype(DATE_DTYPE)


def _parse_counts(text: pd.Series[str]) -> pd.Series[int]:
    """Read integral counts, retaining nulls and rejecting fractional values."""
    return pd.to_numeric(text).astype("Int64")


def _parse_floats(text: pd.Series[str]) -> pd.Series[float]:
    """Read nullable decimal values."""
    return pd.to_numeric(text).astype("Float64")


def parse_listings(source: pd.DataFrame, city: str) -> pd.DataFrame:
    """Type all contract fields and split the bathroom count from its kind."""
    listings = source.rename(columns={"id": "listing_id"})
    parsers: dict[str, Callable[[pd.Series[str]], pd.Series]] = {
        **dict.fromkeys(COUNT_COLUMNS, _parse_counts),
        **dict.fromkeys(FLOAT_COLUMNS, _parse_floats),
        **dict.fromkeys(DATE_COLUMNS, _parse_dates),
        "host_is_superhost": parse_boolean,
        "price": parse_price,
        "amenities": lambda text: text.map(parse_amenities, na_action="ignore"),
    }
    for column, parse in parsers.items():
        try:
            listings[column] = parse(source[column])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{city}: invalid {column}: {error}") from error

    try:
        bathroom_values = {
            value: parse_bathrooms(value)
            for value in source["bathrooms_text"].dropna().unique()
        }
    except ValueError as error:
        raise ValueError(f"{city}: {error}") from error

    return listings.rename(columns={"price": "price_brl"}).assign(
        bathrooms=source["bathrooms_text"]
        .map({name: fields[0] for name, fields in bathroom_values.items()})
        .astype("Float64"),
        bathroom_kind=source["bathrooms_text"]
        .map({name: fields[1] for name, fields in bathroom_values.items()})
        .astype("string"),
    )
