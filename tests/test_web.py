"""Check the website export of every edition in catalogue.json.

Run from the repository root:

    uvx --with pillow pytest tests

Each listed project has a web/ folder: the figures (SVGs drawn by figures.py --web, or
WebP crops of the published PNGs), figures.json with their captions and alt text, and
edition.json with the text written by hand.
"""

import json
import re
from pathlib import Path
from typing import Any, cast

import pytest
from PIL import Image, ImageChops, ImageStat

type Json = dict[str, Any]

ROOT = Path(__file__).resolve().parents[1]
LANGS = ("en", "pt")
CAPTION_FIELDS = ("title", "subtitle", "source", "alt")


def _read(path: Path) -> Json:
    return cast(Json, json.loads(path.read_text(encoding="utf-8")))


def _numbers(text: str) -> set[str]:
    # Digit groups without separators, so 23.1 and 23,1 match; 1.23 and 123 also do.
    return {re.sub(r"[.,]", "", n) for n in re.findall(r"\d+(?:[.,]\d+)*", text)}


CATALOGUE = _read(ROOT / "catalogue.json")["editions"]
EDITIONS = [entry["edition"] for entry in CATALOGUE]


@pytest.fixture(params=CATALOGUE, ids=EDITIONS)
def entry(request: pytest.FixtureRequest) -> Json:
    """Return one catalogue entry."""
    return cast(Json, request.param)


def test_catalogue_lists_each_project_once() -> None:
    """Keep numbers unique, folders real and at most four editions featured."""
    assert len(set(EDITIONS)) == len(EDITIONS)
    for entry in CATALOGUE:
        folder = ROOT / entry["dir"]
        assert folder.parent == ROOT / "projects" and folder.is_dir()
        assert folder.name.startswith(entry["edition"] + "-")
        assert isinstance(entry["featured"], bool)
    assert sum(entry["featured"] for entry in CATALOGUE) <= 4


def test_text_is_complete_and_traceable(entry: Json) -> None:
    """Require the text in both languages and trace the finding's numbers."""
    project = ROOT / entry["dir"]
    edition = _read(project / "web/edition.json")
    assert edition["edition"] == entry["edition"]
    for field in ("title", "finding", "limit"):
        for lang in LANGS:
            assert edition[field][lang].strip(), f"{field}.{lang}"
    assert edition.get("post", "https://www.linkedin.com/").startswith(
        "https://www.linkedin.com/"
    )
    table = (ROOT / "README.md").read_text(encoding="utf-8")
    titles = dict(re.findall(r"(?m)^\s*\|\s*\*\*(\d{3})\s+(.+?)\*\*\s*\|", table))
    assert titles[entry["edition"]] == edition["title"]["en"]
    available = _numbers((project / "README.md").read_text(encoding="utf-8"))
    for field in ("finding", "limit"):
        for lang in LANGS:
            assert not _numbers(edition[field][lang]) - available, f"{field}.{lang}"


def test_every_figure_has_files_and_a_caption(entry: Json) -> None:
    """Match the listed figures to their files and captions, and nothing else."""
    web = ROOT / entry["dir"] / "web"
    figures = _read(web / "edition.json")["figures"]
    stems = [figure["stem"] for figure in figures]
    assert stems and len(set(stems)) == len(stems)
    if len(figures) > 1:
        for figure in figures:
            assert all(figure["label"][lang].strip() for lang in LANGS)
    captions = _read(web / "figures.json")
    assert set(captions) == set(stems)
    expected = {"edition.json", "figures.json"}
    for stem in stems:
        for field in CAPTION_FIELDS:
            assert all(captions[stem][field][lang].strip() for lang in LANGS)
        suffix = ".webp" if "crop" in captions[stem] else ".svg"
        expected |= {f"{stem}_{lang}{suffix}" for lang in LANGS}
    assert {path.name for path in web.iterdir()} == expected


def _crop_error(
    source: Image.Image, target: Image.Image, box: tuple[int, int, int, int]
) -> float:
    difference = ImageChops.difference(source.crop(box), target)
    return float(sum(ImageStat.Stat(difference).mean))


def test_crops_match_the_published_images(entry: Json) -> None:
    """Check that each WebP is the published PNG cut at its recorded box.

    WebP is lossy and encoders differ by version, so the files are not compared byte
    for byte. Instead the recorded box must match the WebP better than the same box
    moved by one pixel in any direction.
    """
    project = ROOT / entry["dir"]
    for stem, caption in _read(project / "web/figures.json").items():
        for lang, (left, top, right, bottom) in caption.get("crop", {}).items():
            with (
                Image.open(project / "figures" / f"{stem}_{lang}.png") as published,
                Image.open(project / "web" / f"{stem}_{lang}.webp") as crop,
            ):
                source, target = published.convert("RGB"), crop.convert("RGB")
            assert target.size == (right - left, bottom - top), f"{stem}_{lang}"
            errors = [
                _crop_error(source, target, (left + x, top + y, right + x, bottom + y))
                for x, y in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
            ]
            assert errors[0] < min(errors[1:]), f"{stem}_{lang}"
