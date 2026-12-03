"""Download ANAC's Voo Regular Ativo (VRA) monthly CSV files."""

import argparse
import csv
import hashlib
import json
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.parse import quote, unquote, urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from requests.exceptions import ChunkedEncodingError, ContentDecodingError
from urllib3.util import Retry

from pipeline.provenance import (
    Retrieval,
    RetrievalRecord,
    read_retrieval,
    verify_source_hashes,
)
from pipeline.schema import COLUMNS

# The only address not read from a listing: the root of ANAC's VRA tree.
# quote() percent-encodes spaces, accents and parentheses; "/" is left as is.
VRA_ROOT = "https://sistemas.anac.gov.br" + quote(
    "/dadosabertos/Voos e operações aéreas/Voo Regular Ativo (VRA)/"
)

# Raw files go next to this script, whatever folder it is run from.
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
RETRIEVAL_PATH = RAW_DIR / "retrieval.json"
# Identify the project to ANAC's server, as 002 did with IBGE.
USER_AGENT = "DataVerso/003 (+https://github.com/jhlopesalves/DataVerso)"
TIMEOUT_SECONDS = 30
BODY_ATTEMPTS = 3


def list_entries(session: requests.Session, url: str) -> list[str]:
    """Return the links of an nginx index page, without the parent-folder link.

    Parameters
    ----------
    session : requests.Session
        Session carrying the retry policy and the project's User-Agent.
    url : str
        Address of the index page, ending in ``/``.

    Returns
    -------
    list[str]
        Percent-encoded ``href`` values in listing order; folders end in ``/``.

    Raises
    ------
    requests.HTTPError
        If the server answers with an error status.
    """
    response = session.get(url, timeout=TIMEOUT_SECONDS)
    # Turn an HTTP error status (404, 500...) into an exception instead of HTML.
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    # Every entry is an <a href="...">; "../" points back up a level.
    return [
        str(link["href"]) for link in soup.select("a[href]") if link["href"] != "../"
    ]


def fetch_csv(session: requests.Session, url: str) -> tuple[bytes, RetrievalRecord]:
    """Fetch one complete response and record its provenance.

    The adapter retries requests up to the response headers. Interrupted body
    reads need a fresh request because they occur outside the adapter.
    """
    for attempt in range(BODY_ATTEMPTS):
        with session.get(url, timeout=TIMEOUT_SECONDS, stream=True) as response:
            response.raise_for_status()
            if response.status_code == HTTPStatus.PARTIAL_CONTENT:
                raise ValueError(f"Unexpected partial response: {url}")
            try:
                content = response.content
            except ChunkedEncodingError, ContentDecodingError, requests.ConnectionError:
                if attempt == BODY_ATTEMPTS - 1:
                    raise
            else:
                break
        sleep(2**attempt)

    metadata_end = content.find(b"\n") + 1
    header_end = content.find(b"\n", metadata_end)
    metadata_line = content[:metadata_end].decode("utf-8-sig").strip()
    if not metadata_line.startswith("Atualizado em:"):
        raise ValueError(f"Missing ANAC metadata line: {url}")
    if header_end == -1:
        header_end = len(content)
    header = content[metadata_end:header_end].decode("utf-8").rstrip("\r")
    if next(csv.reader([header], delimiter=";")) != list(COLUMNS):
        raise ValueError(f"Unexpected VRA header: {url}")

    return content, RetrievalRecord(
        url=response.url,
        bytes=len(content),
        last_modified=response.headers["Last-Modified"],
        etag=response.headers["ETag"],
        retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
        generated_on=metadata_line.removeprefix("Atualizado em:").strip(),
        sha256_from_header=hashlib.sha256(
            memoryview(content)[metadata_end:]
        ).hexdigest(),
    )


def collect_file(
    session: requests.Session, url: str, raw_path: Path, retrieval: Retrieval
) -> None:
    """Validate an existing file or publish a newly retrieved file and its record."""
    file_name = raw_path.name
    if raw_path.exists():
        if file_name not in retrieval:
            raise ValueError(f"Existing VRA file has no retrieval record: {raw_path}")
        verify_source_hashes(raw_path.parent, {file_name: retrieval[file_name]})
        print(f"{file_name:<16} already saved, skipped")
        return

    content, metadata = fetch_csv(session, url)
    updated = {**retrieval, file_name: metadata}
    retrieval_path = raw_path.with_name(RETRIEVAL_PATH.name)
    with TemporaryDirectory(dir=raw_path.parent, prefix=".download-") as staging:
        staged = Path(staging)
        (staged / file_name).write_bytes(content)
        (staged / retrieval_path.name).write_text(
            json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # A manifest entry without its raw file can be repaired by the next run.
        (staged / retrieval_path.name).replace(retrieval_path)
        (staged / file_name).replace(raw_path)

    retrieval[file_name] = metadata
    print(f"{file_name:<16} {len(content):>12,} bytes")


def main() -> None:
    """Download the monthly CSV files of the years given on the command line."""
    parser = argparse.ArgumentParser(description="Download ANAC's VRA monthly CSVs.")
    parser.add_argument("years", nargs="+", help="years to download, e.g. 2025")
    years: list[str] = parser.parse_args().years

    # Retry transient failures (rate limits, server errors) with growing waits.
    retry = Retry(total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    session.mount("https://", HTTPAdapter(max_retries=retry))

    # Map each year to its folder link as listed: {"2025": "2025/", ...}.
    year_hrefs = {href.rstrip("/"): href for href in list_entries(session, VRA_ROOT)}
    unknown_years = sorted(set(years) - year_hrefs.keys())
    if unknown_years:
        # Prints the usage line and the message, then exits with status 2.
        parser.error(f"not on ANAC's server: {', '.join(unknown_years)}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    # Keep the records of earlier runs, so files skipped below keep theirs.
    retrieval = read_retrieval(RETRIEVAL_PATH) if RETRIEVAL_PATH.exists() else {}

    for year in years:
        year_url = urljoin(VRA_ROOT, year_hrefs[year])
        for month_href in list_entries(session, year_url):
            month_url = urljoin(year_url, month_href)
            csv_hrefs = [
                href
                for href in list_entries(session, month_url)
                if href.endswith(".csv")
            ]
            if not csv_hrefs:
                print(f"{unquote(month_href):<16} no CSV yet")
                continue
            # One CSV per month folder; unpacking raises if there are several.
            (csv_href,) = csv_hrefs

            # Save under the server's file name, decoded for the local disk.
            raw_path = RAW_DIR / unquote(csv_href)
            collect_file(session, urljoin(month_url, csv_href), raw_path, retrieval)


if __name__ == "__main__":
    main()
