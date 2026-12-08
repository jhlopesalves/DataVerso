"""Extract exact amenity names into a listing-level long table."""

import json
import unicodedata
from collections import defaultdict

import pandas as pd


def parse_amenities(text: str) -> list[str]:
    """Decode one source field as a JSON array of strings."""
    names = json.loads(text)
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError(f"Expected a JSON array of amenity names: {text!r}")
    return [str(name) for name in names]


def normalise_amenity(name: str) -> str:
    """Normalise Unicode, surrounding whitespace and case in an exact name."""
    return unicodedata.normalize("NFC", name).strip().casefold()


def expand_amenities(
    city: str, listing_ids: pd.Series[str], amenities: pd.Series[list[str]]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Emit distinct listing-name pairs and count raw spellings for merged names."""
    spellings: dict[str, set[str]] = defaultdict(set)
    pairs: list[tuple[str, str]] = []
    for listing_id, raw_names in zip(listing_ids, amenities, strict=True):
        names: dict[str, None] = {}
        for raw_name in raw_names:
            name = normalise_amenity(raw_name)
            spellings[name].add(raw_name)
            # Use insertion order to retain the first occurrence in the JSON array.
            names[name] = None
        pairs.extend((listing_id, name) for name in names)

    frame = (
        pd.DataFrame(pairs, columns=["listing_id", "amenity"])
        .astype("string")
        .assign(city=city)
    )
    merges = {name: len(raw) for name, raw in sorted(spellings.items()) if len(raw) > 1}
    return frame[["city", "listing_id", "amenity"]].astype({"city": "string"}), merges
