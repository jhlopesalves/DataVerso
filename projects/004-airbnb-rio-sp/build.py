"""Build the two Inside Airbnb tables with ``uv run python build.py``."""

import json
from pathlib import Path

import pandas as pd

from collect import RAW_DIR, RETRIEVAL_NAME, read_retrieval, verify_source_hashes
from pipeline.amenities import expand_amenities
from pipeline.ingestion import parse_listings, read_listings
from pipeline.listings import check_neighbourhoods, select_population
from pipeline.provenance import snapshots_from_retrieval
from pipeline.schema import DATE_DTYPE, OUTPUT_COLUMNS, REQUIRED_COLUMNS
from pipeline.storage import BuildManifest, CityManifest, scraped_range, write_outputs

PROCESSED_DIR = Path(__file__).resolve().parent / "data" / "processed"


def main() -> None:
    """Verify snapshots and publish listings with the source of each minimum stay."""
    retrieval = read_retrieval(RAW_DIR / RETRIEVAL_NAME)
    verify_source_hashes(RAW_DIR, retrieval)
    snapshots = snapshots_from_retrieval(RAW_DIR, retrieval)

    listing_frames = []
    amenity_frames = []
    cities = {}
    maps = {}
    for snapshot in snapshots:
        city = snapshot.city
        source = read_listings(snapshot.listings, city)
        listings = parse_listings(source, city)
        neighbourhoods = check_neighbourhoods(
            city, source["neighbourhood_cleansed"], snapshot.neighbourhoods
        )
        selected, population_steps = select_population(listings)
        has_amenities = selected["amenities"].notna()
        amenities, spelling_merges = expand_amenities(
            city,
            selected.loc[has_amenities, "listing_id"],
            selected.loc[has_amenities, "amenities"],
        )
        selected = selected.assign(
            city=pd.Series(city, index=selected.index, dtype="string"),
            snapshot_date=pd.Series(
                snapshot.snapshot_date, index=selected.index, dtype=DATE_DTYPE
            ),
        )

        listing_frames.append(selected[OUTPUT_COLUMNS])
        amenity_frames.append(amenities)
        maps[city] = snapshot.neighbourhoods
        non_null_share = source.notna().mean()
        cities[city] = CityManifest(
            snapshot_date=snapshot.snapshot_date.isoformat(),
            last_scraped=scraped_range(listings["last_scraped"]),
            population_steps=population_steps,
            calendar_fallbacks=int(
                selected["minimum_stay_source"].eq("calendar average").sum()
            ),
            non_null_share={
                column: float(non_null_share[column]) for column in REQUIRED_COLUMNS
            },
            neighbourhood_check=neighbourhoods,
            amenity_raw_spellings_for_merged_names=spelling_merges,
        )

    manifest = BuildManifest(
        cities=cities,
        source_sha256={name: retrieval[name]["sha256"] for name in sorted(retrieval)},
        output_sha256={},
    )
    write_outputs(
        PROCESSED_DIR,
        pd.concat(listing_frames, ignore_index=True),
        pd.concat(amenity_frames, ignore_index=True),
        maps,
        manifest,
    )
    print(
        json.dumps(
            {city: summary["population_steps"] for city, summary in cities.items()},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
