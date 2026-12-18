"""Check the website export in web/ against itself, the catalogue and the READMEs."""

import json
import re
from pathlib import Path
from typing import Any, cast

import pytest

type Json = dict[str, Any]

PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parents[1]
WEB = PROJECT / "web"
LANGS = ("en", "pt")
CAPTION_FIELDS = ("title", "subtitle", "source", "alt")


def _read(path: Path) -> Json:
    return cast(Json, json.loads(path.read_text(encoding="utf-8")))


def _numbers(text: str) -> set[str]:
    # Digit groups without separators, so 23.1 and 23,1 match; 1.23 and 123 also do.
    return {re.sub(r"[.,]", "", n) for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


@pytest.fixture(scope="module")
def edition() -> Json:
    """Return the edition's authored text."""
    return _read(WEB / "edition.json")


def test_catalogue_lists_this_project(edition: Json) -> None:
    """Find the project in the catalogue under its own number."""
    entries = _read(REPOSITORY / "catalogue.json")["editions"]
    matches = [e for e in entries if e["dir"] == f"projects/{PROJECT.name}"]
    assert len(matches) == 1
    assert matches[0]["edition"] == edition["edition"] == PROJECT.name[:3]
    assert isinstance(matches[0]["featured"], bool)


def test_text_is_complete_in_both_languages(edition: Json) -> None:
    """Require the title, finding and limitation in English and Portuguese."""
    for field in ("title", "finding", "limit"):
        for lang in LANGS:
            assert edition[field][lang].strip(), f"{field}.{lang}"
    assert edition["post"].startswith("https://www.linkedin.com/")


def test_english_title_matches_the_readme_table(edition: Json) -> None:
    """Keep the title identical to the edition's row in the repository README."""
    table = (REPOSITORY / "README.md").read_text(encoding="utf-8")
    titles = dict(re.findall(r"(?m)^\s*\|\s*\*\*(\d{3})\s+(.+?)\*\*\s*\|", table))
    assert titles[edition["edition"]] == edition["title"]["en"]


def test_finding_numbers_appear_in_the_project_readme(edition: Json) -> None:
    """Trace every number in the finding and limitation to the project notes."""
    available = _numbers((PROJECT / "README.md").read_text(encoding="utf-8"))
    for field in ("finding", "limit"):
        for lang in LANGS:
            assert not _numbers(edition[field][lang]) - available, f"{field}.{lang}"


def test_every_figure_has_files_and_a_caption(edition: Json) -> None:
    """Match the listed figures to the SVGs and to the generated captions."""
    figures = edition["figures"]
    stems = [figure["stem"] for figure in figures]
    assert stems and len(set(stems)) == len(stems)
    if len(figures) > 1:
        for figure in figures:
            assert all(figure["label"][lang].strip() for lang in LANGS)
    captions = _read(WEB / "figures.json")
    assert set(captions) == set(stems)
    for stem in stems:
        for field in CAPTION_FIELDS:
            assert all(captions[stem][field][lang].strip() for lang in LANGS)
        for lang in LANGS:
            assert (WEB / f"{stem}_{lang}.svg").read_bytes().startswith(b"<?xml")
    expected = {f"{stem}_{lang}.svg" for stem in stems for lang in LANGS}
    expected |= {"edition.json", "figures.json"}
    assert {path.name for path in WEB.iterdir()} == expected
