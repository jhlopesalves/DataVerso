"""Audit the population with ``uv run --group audit python -m audits.population``."""

import json
import re
from pathlib import Path
from typing import cast

import duckdb
from duckdb.sqltypes import VARCHAR

from collect import RAW_DIR, RETRIEVAL_NAME, read_retrieval, verify_source_hashes
from pipeline.provenance import snapshots_from_retrieval
from pipeline.storage import BuildManifest

SQL_PATH = Path(__file__).with_suffix(".sql")
PROCESSED_DIR = SQL_PATH.parents[1] / "data" / "processed"
WHITESPACE = re.compile(r"\s+")
STEP_LABELS = (
    "raw listings",
    "price present and positive",
    "minimum stay known",
    "minimum stay at most 90 nights",
    "coordinates and neighbourhood present",
)


def main() -> None:
    """Recount eligibility, retained calendar fallbacks and amenities in DuckDB."""
    retrieval = read_retrieval(RAW_DIR / RETRIEVAL_NAME)
    verify_source_hashes(RAW_DIR, retrieval)
    manifest = cast(
        BuildManifest,
        json.loads((PROCESSED_DIR / "manifest.json").read_text(encoding="utf-8")),
    )
    if manifest["source_sha256"] != {
        path: record["sha256"] for path, record in retrieval.items()
    }:
        raise ValueError("Processed manifest source hashes differ from retrieval.json")

    sql = SQL_PATH.read_text(encoding="utf-8")
    with duckdb.connect() as connection:
        # SQL lower() does not implement full Unicode casefolding.
        connection.create_function("fold_case", str.casefold, [VARCHAR], VARCHAR)
        connection.create_function(
            "strip_text", lambda text: text.strip(), [VARCHAR], VARCHAR
        )
        connection.create_function(
            "collapse_whitespace",
            lambda text: WHITESPACE.sub(" ", text).strip(),
            [VARCHAR],
            VARCHAR,
        )
        totals = connection.read_parquet(
            str(PROCESSED_DIR / "amenities.parquet")
        ).aggregate("city, count(*), count(DISTINCT amenity)", "city")
        actual = {city: (pairs, names) for city, pairs, names in totals.fetchall()}
        extra_cities = actual.keys() - manifest["cities"].keys()
        if extra_cities:
            raise ValueError(f"Unexpected cities in amenities.parquet: {extra_cities}")

        for snapshot in snapshots_from_retrieval(RAW_DIR, retrieval):
            city = snapshot.city
            connection.read_csv(
                str(snapshot.listings), all_varchar=True, header=True, delimiter=","
            ).create_view("raw_listings", replace=True)
            connection.execute(sql)

            ((*counts, fallbacks),) = connection.table("population_steps").fetchall()
            audited = dict(zip(STEP_LABELS, counts, strict=True))
            recorded = manifest["cities"][city]["population_steps"]
            if audited != recorded:
                raise ValueError(
                    f"{city}: DuckDB {audited} differs from build {recorded}"
                )

            recorded_fallbacks = manifest["cities"][city]["calendar_fallbacks"]
            if fallbacks != recorded_fallbacks:
                raise ValueError(
                    f"{city}: DuckDB counted {fallbacks:,} retained calendar "
                    f"fallbacks, manifest records {recorded_fallbacks:,}"
                )

            ((pairs, names),) = connection.table("amenity_counts").fetchall()
            actual_pairs, actual_names = actual.get(city, (0, 0))
            if (actual_pairs, actual_names) != (pairs, names):
                raise ValueError(
                    f"{city}: DuckDB counted {pairs:,} listing-name pairs and "
                    f"{names:,} names, while Parquet has {actual_pairs:,} rows and "
                    f"{actual_names:,} names"
                )

            print(city)
            for label, count in audited.items():
                print(f"  {label:<40} {count:>10,}  matches manifest")
            print(
                f"  {'retained calendar fallbacks':<40} {fallbacks:>10,}"
                "  matches manifest"
            )
            for label, count in (
                ("distinct listing-amenity pairs", pairs),
                ("distinct normalised amenity names", names),
            ):
                print(f"  {label:<40} {count:>10,}  matches amenities.parquet")


if __name__ == "__main__":
    main()
