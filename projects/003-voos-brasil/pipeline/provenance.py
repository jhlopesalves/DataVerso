"""Read and verify collection metadata for the ANAC VRA files."""

import hashlib
import json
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
    retrieval = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(retrieval, dict):
        raise ValueError(f"Expected file records in {path}")

    for file_name, metadata in retrieval.items():
        if file_name in {"", ".", ".."} or Path(file_name).name != file_name:
            raise ValueError(f"Expected a local file name in {path}: {file_name!r}")
        if not isinstance(metadata, dict) or not isinstance(
            metadata.get("sha256_from_header"), str
        ):
            raise ValueError(f"Missing or invalid source digest in {path}: {file_name}")

    return cast(Retrieval, retrieval)


def verify_source_hashes(raw_dir: Path, retrieval: Retrieval) -> None:
    """Verify each file's SHA-256 digest from its CSV header through EOF."""
    for file_name, metadata in retrieval.items():
        with (raw_dir / file_name).open("rb") as source:
            source.readline()  # ANAC's metadata line precedes the hashed CSV.
            actual_hash = hashlib.file_digest(source, "sha256").hexdigest()

        if actual_hash != metadata["sha256_from_header"]:
            raise ValueError(f"Source hash mismatch: {file_name}")
