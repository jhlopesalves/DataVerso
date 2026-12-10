"""Pair verified manifest entries by city and snapshot date."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from collect import LISTINGS, NEIGHBOURHOODS, Retrieval


@dataclass(frozen=True)
class Snapshot:
    """The listings CSV and matching neighbourhood map for a city."""

    city: str
    snapshot_date: date
    listings: Path
    neighbourhoods: Path


def snapshots_from_retrieval(raw_dir: Path, retrieval: Retrieval) -> list[Snapshot]:
    """Require one complete file pair, with a single date, for each recorded city."""
    if not retrieval:
        raise ValueError("No Inside Airbnb files in retrieval.json")

    sources: dict[str, dict[date, list[Path]]] = {}
    for file_name, record in retrieval.items():
        city = record["city"]
        snapshot_date = date.fromisoformat(record["snapshot_date"])
        dates = sources.setdefault(city, {})
        dates.setdefault(snapshot_date, []).append(raw_dir / file_name)

    snapshots = []
    for city, dates in sorted(sources.items()):
        if len(dates) != 1:
            raise ValueError(f"{city}: multiple snapshot dates in retrieval.json")
        ((snapshot_date, paths),) = dates.items()
        files = {path.name: path for path in paths}
        if len(paths) != 2 or files.keys() != {LISTINGS, NEIGHBOURHOODS}:
            raise ValueError(f"{city}: expected one listings CSV and one GeoJSON")
        snapshots.append(
            Snapshot(city, snapshot_date, files[LISTINGS], files[NEIGHBOURHOODS])
        )
    return snapshots
