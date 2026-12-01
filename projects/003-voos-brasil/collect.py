"""Download ANAC's Voo Regular Ativo (VRA) monthly CSV files."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, unquote, urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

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
    retrieval: dict[str, dict[str, str | int]] = (
        json.loads(RETRIEVAL_PATH.read_text(encoding="utf-8"))
        if RETRIEVAL_PATH.exists()
        else {}
    )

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
            # Only complete files ever get their final name, so existing means done.
            if raw_path.exists():
                print(f"{raw_path.name:<16} already saved, skipped")
                continue

            response = session.get(
                urljoin(month_url, csv_href), timeout=TIMEOUT_SECONDS
            )
            response.raise_for_status()
            content = response.content

            # Line 1 is "Atualizado em: <date>"; the header and records follow it.
            first_line, from_header = content.split(b"\n", maxsplit=1)
            retrieval[raw_path.name] = {
                "url": response.url,
                "bytes": len(content),
                "last_modified": response.headers["Last-Modified"],
                "etag": response.headers["ETag"],
                "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
                # utf-8-sig drops the BOM; strip() drops the trailing \r of CRLF.
                "generated_on": first_line.decode("utf-8-sig")
                .removeprefix("Atualizado em:")
                .strip(),
                # Unchanged when ANAC regenerates the file without changing a record.
                "sha256_from_header": hashlib.sha256(from_header).hexdigest(),
            }

            # Record first, file second: a record without its file is repaired by
            # the next run, a file without its record would never be.
            partial_record = RETRIEVAL_PATH.with_name(f"{RETRIEVAL_PATH.name}.part")
            partial_record.write_text(
                json.dumps(retrieval, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            partial_record.replace(RETRIEVAL_PATH)

            # Write to a temporary sibling, then rename it in one step: an interrupted
            # run leaves at most a .part file, never a truncated file under the final
            # name.
            partial_path = raw_path.with_name(f"{raw_path.name}.part")
            partial_path.write_bytes(content)
            partial_path.replace(raw_path)
            print(f"{raw_path.name:<16} {len(content):>12,} bytes")


if __name__ == "__main__":
    main()
