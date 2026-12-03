"""Exercise collection and recovery against synthetic responses only."""

import json
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests
from requests.exceptions import ChunkedEncodingError

import collect
from pipeline.provenance import Retrieval, read_retrieval, verify_source_hashes

type WriteVra = Callable[[str, list[dict[str, str]]], Path]

CSV_URL = "https://example.test/VRA_20251.csv"


class InterruptedResponse(requests.Response):
    """Simulate a transport failure after headers have been received."""

    @property
    def content(self) -> bytes:
        """Raise the transport exception associated with a truncated response."""
        raise ChunkedEncodingError("response ended prematurely")


def prepare_response(response: requests.Response, content: bytes) -> requests.Response:
    """Make a response that can be consumed without a network connection."""
    response.status_code = 200
    response.url = CSV_URL
    response.headers.update(
        {
            "Last-Modified": "Sat, 01 Feb 2025 00:00:00 GMT",
            "ETag": '"fixture"',
        }
    )
    response.raw = BytesIO(content)
    return response


def test_collect_retries_interrupted_body_and_saves_compatible_provenance(
    tmp_path: Path,
    write_vra: WriteVra,
    flight: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recover a manifest-only download after an interrupted response body."""
    content = write_vra("fixture.csv", [flight]).read_bytes()
    raw_path = tmp_path / "VRA_20251.csv"
    retrieval_path = tmp_path / "retrieval.json"
    # Simulate a prior run interrupted after publishing the manifest.
    retrieval_path.write_text('{"VRA_20251.csv": {"sha256_from_header": "old"}}')
    retrieval = read_retrieval(retrieval_path)
    get = Mock(
        side_effect=[
            prepare_response(InterruptedResponse(), b""),
            prepare_response(requests.Response(), content),
        ]
    )
    monkeypatch.setattr(collect, "sleep", Mock())

    with requests.Session() as session:
        monkeypatch.setattr(session, "get", get)
        collect.collect_file(session, CSV_URL, raw_path, retrieval)
        collect.collect_file(session, CSV_URL, raw_path, retrieval)

    assert get.call_count == 2
    assert raw_path.read_bytes() == content
    assert json.loads(retrieval_path.read_text(encoding="utf-8")) == retrieval
    assert retrieval[raw_path.name]["generated_on"] == "2025-02-01"
    assert retrieval[raw_path.name]["bytes"] == len(content)
    verify_source_hashes(tmp_path, retrieval)
    assert not list(tmp_path.glob(".download-*"))


def test_collect_leaves_no_final_file_for_failed_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave the directory empty when all body-read attempts fail."""
    raw_path = tmp_path / "VRA_20251.csv"
    retrieval: Retrieval = {}
    get = Mock(
        side_effect=[prepare_response(InterruptedResponse(), b"") for _ in range(3)]
    )
    monkeypatch.setattr(collect, "sleep", Mock())

    with requests.Session() as session:
        monkeypatch.setattr(session, "get", get)
        with pytest.raises(ChunkedEncodingError, match="response ended prematurely"):
            collect.collect_file(session, CSV_URL, raw_path, retrieval)

    assert get.call_count == 3
    assert not retrieval
    assert not list(tmp_path.iterdir())


def test_collect_refuses_existing_file_without_provenance(
    tmp_path: Path,
    write_vra: WriteVra,
    flight: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve an unrecorded local file without making a request."""
    raw_path = write_vra("VRA_20251.csv", [flight])
    original = raw_path.read_bytes()
    get = Mock()

    with requests.Session() as session:
        monkeypatch.setattr(session, "get", get)
        with pytest.raises(ValueError, match="has no retrieval record"):
            collect.collect_file(session, CSV_URL, raw_path, {})

    assert raw_path.read_bytes() == original
    get.assert_not_called()


@pytest.mark.parametrize(
    ("status", "content", "diagnostic"),
    [
        (206, b"", "Unexpected partial response"),
        (200, b"Atualizado em: 2025-02-01\r\nbad;header\r\n", "Unexpected VRA header"),
    ],
)
def test_collect_rejects_incomplete_or_malformed_http_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    content: bytes,
    diagnostic: str,
) -> None:
    """Reject partial responses and unexpected headers before staging files."""
    response = prepare_response(requests.Response(), content)
    response.status_code = status

    with requests.Session() as session:
        monkeypatch.setattr(session, "get", Mock(return_value=response))
        with pytest.raises(ValueError, match=diagnostic):
            collect.collect_file(session, CSV_URL, tmp_path / "VRA_20251.csv", {})

    assert not list(tmp_path.iterdir())
