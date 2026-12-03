"""Small ANAC VRA fixtures written in the source field order."""

import csv
import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from pipeline.provenance import RetrievalRecord
from pipeline.schema import COLUMNS

type WriteVra = Callable[[str, list[dict[str, str]]], Path]


@pytest.fixture
def flight() -> dict[str, str]:
    """Return a realised domestic regular departure with a five-minute delay."""
    return {
        "airline": "AZU",
        "flight_number": "0042",
        "di_code": "0",
        "line_type": "N",
        "origin": "SBCF",
        "destination": "SBSP",
        "scheduled_departure": "2025-01-31 13:00:00",
        "actual_departure": "2025-01-31 13:05:00",
        "scheduled_arrival": "2025-01-31 14:15:00",
        "actual_arrival": "2025-01-31 14:20:00",
        "status": "REALIZADO",
        "justification_code": "N/A",
    }


@pytest.fixture
def write_vra(tmp_path: Path) -> WriteVra:
    """Write monthly sources with the same BOM and line endings as ANAC."""

    def write(file_name: str, rows: list[dict[str, str]]) -> Path:
        path = tmp_path / file_name
        with path.open("w", encoding="utf-8-sig", newline="") as source:
            source.write("Atualizado em: 2025-02-01\r\n")
            writer = csv.writer(source, delimiter=";", quoting=csv.QUOTE_ALL)
            writer.writerow(COLUMNS)
            writer.writerows([row[name] for name in COLUMNS.values()] for row in rows)
        return path

    return write


@pytest.fixture
def retrieval_record() -> Callable[[Path], RetrievalRecord]:
    """Construct fixed provenance for an on-disk fixture."""

    def record(path: Path) -> RetrievalRecord:
        content = path.read_bytes()
        _, body = content.split(b"\n", maxsplit=1)
        return {
            "url": f"https://example.test/{path.name}",
            "bytes": len(content),
            "last_modified": "Sat, 01 Feb 2025 00:00:00 GMT",
            "etag": '"fixture"',
            "retrieved_at": "2025-02-01T00:00:00+00:00",
            "generated_on": "2025-02-01",
            "sha256_from_header": hashlib.sha256(body).hexdigest(),
        }

    return record
