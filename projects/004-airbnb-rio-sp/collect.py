"""Download the latest listed Inside Airbnb snapshot for each requested city."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict, cast
from urllib.parse import unquote, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

DATA_PAGE = "https://insideairbnb.com/get-the-data/"
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
RETRIEVAL_NAME = "retrieval.json"
USER_AGENT = "DataVerso/004 (+https://github.com/jhlopesalves/DataVerso)"
TIMEOUT_SECONDS = 30
LISTINGS = "listings.csv.gz"
NEIGHBOURHOODS = "neighbourhoods.geojson"
REQUIRED_FILES = (LISTINGS, NEIGHBOURHOODS)
SNAPSHOT_PATH = re.compile(
    r"/(?P<city>[^/]+)/(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})/"
    r"(?:data|visualisations)/(?P<name>[^/]+)$"
)


class RetrievalRecord(TypedDict):
    """Provenance for one complete downloaded file."""

    city: str
    snapshot_date: str
    url: str
    bytes: int
    last_modified: str | None
    etag: str | None
    retrieved_at: str
    sha256: str


type Retrieval = dict[str, RetrievalRecord]


@dataclass(frozen=True)
class Download:
    """A file discovered on the source page for a particular city and date."""

    city: str
    snapshot_date: date
    name: str
    url: str

    @property
    def relative_path(self) -> str:
        """Place the source filename in its city and snapshot date directory."""
        return f"{self.city}/{self.snapshot_date}/{self.name}"


def read_retrieval(path: Path) -> Retrieval:
    """Load the collection manifest keyed by paths relative to the raw directory."""
    return cast(Retrieval, json.loads(path.read_text(encoding="utf-8")))


def verify_source_hashes(raw_dir: Path, retrieval: Retrieval) -> None:
    """Verify the SHA-256 digest of each recorded file, including compressed CSVs."""
    for file_name, record in retrieval.items():
        with (raw_dir / file_name).open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != record["sha256"]:
            raise ValueError(f"Source hash mismatch: {file_name}")


def city_key(city: str) -> str:
    """Percent-decode the path segment and compare without accents or case."""
    city = unicodedata.normalize("NFC", unquote(city)).casefold()
    return "".join(
        char
        for char in unicodedata.normalize("NFD", city)
        if not unicodedata.combining(char)
    )


def discover_downloads(
    html: bytes, page_url: str, cities: Sequence[str]
) -> list[Download]:
    """Read snapshot dates and file URLs exclusively from anchor hrefs.

    Determine the latest date from all snapshot links for each requested city.
    Both required files must be listed for that date.
    """
    requested = {city_key(city): city for city in cities}
    snapshots: dict[str, dict[date, dict[str, Download]]] = {
        key: {} for key in requested
    }
    soup = BeautifulSoup(html, "html.parser")
    for link in soup.select("a[href]"):
        url = urljoin(page_url, str(link["href"]))
        match = SNAPSHOT_PATH.search(urlsplit(url).path)
        if match is None or (key := city_key(match["city"])) not in requested:
            continue
        city = unicodedata.normalize("NFC", unquote(match["city"]))
        snapshot_date = date.fromisoformat(match["date"])
        name = unquote(match["name"])
        files = snapshots[key].setdefault(snapshot_date, {})
        files[name] = Download(city, snapshot_date, name, url)

    downloads: list[Download] = []
    for key, city_argument in requested.items():
        dates = snapshots[key]
        if not dates:
            raise ValueError(f"No Inside Airbnb snapshot found for {city_argument!r}")
        latest = max(dates)
        files = dates[latest]
        missing = set(REQUIRED_FILES) - files.keys()
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"{city_argument} {latest}: missing links for {names}")
        downloads.extend(files[name] for name in REQUIRED_FILES)
    return downloads


def collect_file(
    session: requests.Session, download: Download, retrieval: Retrieval
) -> None:
    """Verify a saved file or publish its download and provenance via staging."""
    relative_path = download.relative_path
    raw_path = RAW_DIR / relative_path
    snapshot_date = download.snapshot_date.isoformat()
    if raw_path.exists():
        if relative_path not in retrieval:
            raise ValueError(f"Existing file has no retrieval record: {raw_path}")
        verify_source_hashes(RAW_DIR, {relative_path: retrieval[relative_path]})
        print(f"{relative_path} already saved, skipped")
        return

    # A new snapshot replaces the previous date in the active manifest.
    updated = {
        name: record
        for name, record in retrieval.items()
        if city_key(record["city"]) != city_key(download.city)
        or record["snapshot_date"] == snapshot_date
    }
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RAW_DIR, prefix=".download-") as staging:
        staged = Path(staging)
        staged_file = staged / download.name
        digest = hashlib.sha256()
        with (
            session.get(download.url, timeout=TIMEOUT_SECONDS, stream=True) as response,
            staged_file.open("wb") as output,
        ):
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=128 * 1024):
                output.write(chunk)
                digest.update(chunk)

            updated[relative_path] = RetrievalRecord(
                city=download.city,
                snapshot_date=snapshot_date,
                url=response.url,
                bytes=output.tell(),
                last_modified=response.headers.get("Last-Modified"),
                etag=response.headers.get("ETag"),
                retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
                sha256=digest.hexdigest(),
            )

        staged_manifest = staged / RETRIEVAL_NAME
        staged_manifest.write_text(
            json.dumps(updated, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        # A record whose file was never published is repaired on the next run.
        staged_manifest.replace(RAW_DIR / RETRIEVAL_NAME)
        staged_file.replace(raw_path)

    retrieval.clear()
    retrieval.update(updated)
    print(f"{relative_path} {updated[relative_path]['bytes']:>12,} bytes")


def main() -> None:
    """Download both files for the latest listed snapshot of each city."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cities", nargs="+", help="city path segments")
    cities: list[str] = parser.parse_args().cities

    retry = Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        session.mount("https://", HTTPAdapter(max_retries=retry))
        with session.get(DATA_PAGE, timeout=TIMEOUT_SECONDS) as response:
            response.raise_for_status()
            try:
                downloads = discover_downloads(response.content, response.url, cities)
            except ValueError as error:
                parser.error(str(error))

        manifest = RAW_DIR / RETRIEVAL_NAME
        retrieval = read_retrieval(manifest) if manifest.exists() else {}
        for download in downloads:
            collect_file(session, download, retrieval)


if __name__ == "__main__":
    main()
