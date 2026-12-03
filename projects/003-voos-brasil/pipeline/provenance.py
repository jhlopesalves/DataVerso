"""Read and verify collection metadata for the ANAC VRA files."""

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict, cast


class RetrievalRecord(TypedDict):
    """Metadata recorded when one monthly CSV was downloaded."""

    url: str
    bytes: int
    last_modified: str
    etag: str
    retrieved_at: str
    generated_on: str
    sha256_from_header: str


type Retrieval = dict[str, RetrievalRecord]


def read_retrieval(path: Path) -> Retrieval:
    """Load local file names and their digests, preserving all recorded metadata."""
    return cast(Retrieval, json.loads(path.read_text(encoding="utf-8")))


def require_study_year(file_names: Iterable[str]) -> int:
    """Return the year shared by exactly twelve monthly VRA files.

    Raises
    ------
    ValueError
        If a source name is invalid, or the collection does not represent
        a single complete year. The error lists missing months by year.
    """
    months_by_year: dict[int, set[int]] = defaultdict(set)
    for file_name in file_names:
        match = re.fullmatch(r"VRA_([0-9]{4})([1-9]|1[0-2])\.csv", file_name)
        if match is None:
            raise ValueError(f"Unexpected monthly VRA filename: {file_name}")
        year, month = map(int, match.groups())
        months_by_year[year].add(month)

    months = set(range(1, 13))
    if not months_by_year:
        raise ValueError(f"No VRA source files. Missing months: {sorted(months)}")
    missing = [
        f"{year}: {sorted(months - observed)}"
        for year, observed in sorted(months_by_year.items())
        if observed != months
    ]
    if len(months_by_year) != 1 or missing:
        message = "Expected exactly twelve VRA files from a single year"
        if missing:
            message += f". Missing months by year: {', '.join(missing)}"
        raise ValueError(message)

    return next(iter(months_by_year))


def verify_source_hashes(raw_dir: Path, retrieval: Retrieval) -> None:
    """Verify each file's SHA-256 digest from its CSV header through EOF."""
    for file_name, metadata in retrieval.items():
        with (raw_dir / file_name).open("rb") as source:
            source.readline()  # ANAC's metadata line precedes the hashed CSV.
            actual_hash = hashlib.file_digest(source, "sha256").hexdigest()

        if actual_hash != metadata["sha256_from_header"]:
            raise ValueError(f"Source hash mismatch: {file_name}")
