"""Stage Parquet tables, as-downloaded maps and their deterministic manifest."""

import hashlib
import json
from datetime import date
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import TypedDict

import pandas as pd

from pipeline.listings import NeighbourhoodCheck


class CityManifest(TypedDict):
    """Dates, data coverage, cumulative listing counts and retained fallbacks."""

    snapshot_date: str
    last_scraped: tuple[str, str]
    population_steps: dict[str, int]
    calendar_fallbacks: int
    non_null_share: dict[str, float]
    neighbourhood_check: NeighbourhoodCheck
    amenity_raw_spellings_for_merged_names: dict[str, int]


class BuildManifest(TypedDict):
    """Per-city contract statistics and input and output byte digests."""

    cities: dict[str, CityManifest]
    source_sha256: dict[str, str]
    output_sha256: dict[str, str]


def scraped_range(dates: pd.Series[date]) -> tuple[str, str]:
    """Report the inclusive range of non-null source scrape days."""
    known = dates.dropna()
    return known.min().isoformat(), known.max().isoformat()


def write_outputs(
    output_dir: Path,
    listings: pd.DataFrame,
    amenities: pd.DataFrame,
    maps: dict[str, Path],
    manifest: BuildManifest,
) -> None:
    """Stage all outputs before publication, replacing the manifest last."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".build-") as staging:
        staged = Path(staging)
        listings.to_parquet(staged / "listings.parquet", index=False)
        amenities.to_parquet(staged / "amenities.parquet", index=False)
        for city, source in maps.items():
            copyfile(source, staged / f"{city}.geojson")

        files = sorted(staged.iterdir())
        for path in files:
            with path.open("rb") as output:
                manifest["output_sha256"][path.name] = hashlib.file_digest(
                    output, "sha256"
                ).hexdigest()

        manifest_path = staged / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        for path in (*files, manifest_path):
            path.replace(output_dir / path.name)
