"""Check snapshot selection on a small Inside Airbnb index."""

import pytest

from collect import discover_downloads

PAGE_URL = "https://example.test/get-the-data/"
HTML = b"""
<a href="/brazil/rj/rio-de-janeiro/2026-09-22/data/listings.csv.gz">Old CSV</a>
<a href="/brazil/rj/rio-de-janeiro/2026-09-22/visualisations/neighbourhoods.geojson">
    Map
</a>
<a href="/brazil/rj/rio-de-janeiro/2026-06-01/data/listings.csv.gz">Latest CSV</a>
<a href="/brazil/rj/rio-de-janeiro/2026-06-01/visualisations/neighbourhoods.geojson">
    Map
</a>
<a href="/brazil/sp/s%C3%A3o-paulo/2026-06-01/data/listings.csv.gz">Latest CSV</a>
<a href="/brazil/sp/s%C3%A3o-paulo/2026-06-01/visualisations/neighbourhoods.geojson">
    Map
</a>
<a href="/brazil/sp/s%C3%A3o-paulo/2026-09-14/data/listings.csv.gz">Old CSV</a>
<a href="/brazil/sp/s%C3%A3o-paulo/2026-09-14/visualisations/neighbourhoods.geojson">
    Map
</a>
<a href="/brazil/rj/niteroi/2026-10-01/data/listings.csv.gz">Another city</a>
"""


@pytest.mark.parametrize(
    "sao_paulo", ["sao-paulo", "SA\u0303O-PAULO", "s%C3%A3o-paulo"]
)
def test_discovery_uses_href_dates_and_normalises_city_segments(sao_paulo: str) -> None:
    """Find both links at the latest dates despite misleading labels and order."""
    downloads = discover_downloads(HTML, PAGE_URL, ["rio-de-janeiro", sao_paulo])

    assert [download.relative_path for download in downloads] == [
        "rio-de-janeiro/2026-09-22/listings.csv.gz",
        "rio-de-janeiro/2026-09-22/neighbourhoods.geojson",
        "são-paulo/2026-09-14/listings.csv.gz",
        "são-paulo/2026-09-14/neighbourhoods.geojson",
    ]
    assert downloads[2].url == (
        "https://example.test/brazil/sp/s%C3%A3o-paulo/2026-09-14/data/listings.csv.gz"
    )


def test_discovery_names_missing_city() -> None:
    """Stop when a requested city has no snapshot in the index."""
    with pytest.raises(
        ValueError, match="No Inside Airbnb snapshot found for 'recife'"
    ):
        discover_downloads(HTML, PAGE_URL, ["recife"])


def test_discovery_requires_both_links_at_latest_date() -> None:
    """Fail when the most recent snapshot has an incomplete file pair."""
    latest = b'<a href="/brazil/rj/rio-de-janeiro/2026-10-01/data/reviews.csv.gz">x</a>'
    with pytest.raises(ValueError, match="2026-10-01: missing links"):
        discover_downloads(HTML + latest, PAGE_URL, ["rio-de-janeiro"])
