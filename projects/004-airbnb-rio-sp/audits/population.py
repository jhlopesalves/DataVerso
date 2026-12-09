"""Audit the population with ``uv run --group audit python -m audits.population``."""

import json
from pathlib import Path
from typing import cast

import duckdb
from duckdb.sqltypes import VARCHAR

from collect import RAW_DIR, RETRIEVAL_NAME, read_retrieval, verify_source_hashes
from pipeline.provenance import snapshots_from_retrieval
from pipeline.storage import BuildManifest

SQL_PATH = Path(__file__).with_suffix(".sql")
PROCESSED_DIR = SQL_PATH.parents[1] / "data" / "processed"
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
        actual = dict(
            connection.read_parquet(str(PROCESSED_DIR / "amenities.parquet"))
            .aggregate("city, count(*)", "city")
            .fetchall()
        )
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

            ((expected_amenities,),) = connection.table("amenity_count").fetchall()
            actual_amenities = actual.get(city, 0)
            if expected_amenities != actual_amenities:
                raise ValueError(
                    f"{city}: DuckDB counted {expected_amenities:,} distinct "
                    f"listing-name pairs, Parquet has {actual_amenities:,} rows"
                )

            print(city)
            for label, count in audited.items():
                print(f"  {label:<40} {count:>10,}  matches manifest")
            print(
                f"  {'retained calendar fallbacks':<40} {fallbacks:>10,}"
                "  matches manifest"
            )
            print(
                f"  {'distinct listing-amenity pairs':<40} "
                f"{expected_amenities:>10,}  matches amenities.parquet"
            )


if __name__ == "__main__":
    main()
