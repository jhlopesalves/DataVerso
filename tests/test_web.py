"""Check the website export of every edition in catalogue.json.

Run from the repository root:

    uvx --with pillow --with pyarrow pytest tests

Each listed project has a web/ folder: the figures (SVGs drawn by figures.py --web, or
WebP crops of the published PNGs), figures.json with their captions and alt text, and
edition.json with the wording and results.json with its numerical sources.
"""

import importlib
import json
import math
import re
from collections.abc import Iterator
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


REFERENCE = re.compile(r"\{r:([a-z][a-z0-9_]*)(?::(lower|upper))?\}")
PLACEHOLDER = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*(\[[^\]]*\])?(![rsa])?(:[^{}]*)?\}")
UNSPACED_BRL = re.compile(r"R\$\d")
LITERAL_RESULT = re.compile(r"\d+[.,]\d+|\d\s*%|(?<![\w.])[+−-]\s*\d")
# index_points is a level relative to the index base year, not a difference.
UNITS = {
    "percent",
    "percentage_points",
    "proportion",
    "factor",
    "correlation",
    "count",
    "brl",
    "brl_per_m2",
    "minutes",
    "index_points",
}
# The binning step and confidence level are design choices, not estimates.
THRESHOLDS = {
    ("001", "04_round_numbers", "en"): ("R$ 50,000",),
    ("004", "01_rec_difference", "en"): ("the 95% band",),
    ("004", "01_rec_difference", "pt"): ("a faixa de 95%",),
}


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
    assert "finding" not in edition
    if "name" in edition:
        names = edition["name"]
        assert isinstance(names, dict) and set(names) == set(LANGS)
        for lang, name in names.items():
            assert isinstance(name, str) and name.strip(), f"name.{lang}"
            assert not any(char.isnumeric() for char in name), f"name.{lang}"
    for field in ("title", "limit"):
        for lang in LANGS:
            assert edition[field][lang].strip(), f"{field}.{lang}"
    assert edition.get("post", "https://www.linkedin.com/").startswith(
        "https://www.linkedin.com/"
    )
    table = (ROOT / "README.md").read_text(encoding="utf-8")
    titles = dict(re.findall(r"(?m)^\s*\|\s*\*\*(\d{3})\s+(.+?)\*\*\s*\|", table))
    assert titles[entry["edition"]] == edition["title"]["en"]


def _text_fields(value: object, path: str) -> Iterator[tuple[str, str]]:
    """Keep the full field path, including the language, in test failures."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from _text_fields(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _text_fields(child, f"{path}[{index}]")


@pytest.mark.parametrize("filename", ["edition.json", "figures.json"])
def test_web_text_is_formatted(entry: Json, filename: str) -> None:
    """Only local result references may remain as placeholders in web text."""
    web = ROOT / entry["dir"] / "web"
    records = _read(web / "results.json")["records"]
    for path, text in _text_fields(_read(web / filename), filename):
        label = (entry["edition"], path)
        for match in PLACEHOLDER.finditer(text):
            reference = REFERENCE.fullmatch(match.group())
            assert reference, (label, match.group())
            identifier, field = reference.groups()
            assert identifier in records, (label, identifier)
            assert records[identifier][field or "estimate"] is not None, (
                label,
                match.group(),
            )
        assert not UNSPACED_BRL.search(text), (label, text)


def test_results_are_regenerable_and_findings_resolve(
    entry: Json, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve each finding to exact, local and reproducible numerical records."""
    project = ROOT / entry["dir"]
    web = project / "web"
    edition = _read(web / "edition.json")
    path = web / "results.json"
    payload = _read(path)
    assert set(payload) == {"schema", "edition", "records"}
    assert type(payload["schema"]) is int and payload["schema"] == 1
    assert payload["edition"] == entry["edition"]
    records = payload["records"]
    assert isinstance(records, dict) and records
    for key, fields in records.items():
        assert re.fullmatch(r"[a-z][a-z0-9_]*", key)
        assert fields["quantity"].strip()
        assert fields["unit"] in UNITS
        assert type(fields["decimals"]) is int and -6 <= fields["decimals"] <= 12
        estimate, lower, upper = (fields[name] for name in ("estimate", "lower", "upper"))
        assert type(estimate) in (int, float) and math.isfinite(estimate)
        assert (lower is None) == (upper is None)
        if lower is not None:
            assert type(lower) in (int, float) and math.isfinite(lower)
            assert type(upper) in (int, float) and math.isfinite(upper)
            assert lower <= estimate <= upper, key
        file, separator, selector = fields["source"].partition(", ")
        assert separator and selector
        source = (project / file).resolve()
        assert source.is_relative_to(project / "results") and source.is_file(), key

    seen = set()
    for figure in edition["figures"]:
        if "limit" in figure:
            assert set(figure["limit"]) == set(LANGS)
            assert all(figure["limit"][lang].strip() for lang in LANGS)

    texts = [(figure["stem"], figure["finding"]) for figure in edition["figures"]]
    if "lead" in edition:
        texts.append(("lead", edition["lead"]))
    for stem, translations in texts:
        assert isinstance(translations, dict) and set(translations) == set(LANGS)
        for lang, finding in translations.items():
            label = (edition["edition"], stem, lang)
            assert finding.strip(), label
            for identifier, field in REFERENCE.findall(finding):
                assert identifier in records, (label, identifier)
                assert records[identifier][field or "estimate"] is not None, (
                    label,
                    identifier,
                )
                seen.add(identifier)
            literal = REFERENCE.sub("", finding)
            assert "{" not in literal and "}" not in literal, label
            for threshold in THRESHOLDS.get(label, ()):
                literal = literal.replace(threshold, "")
            assert not LITERAL_RESULT.search(literal), (label, literal)
    assert seen == set(records), set(records) - seen
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    exporter = importlib.import_module("export_results")
    assert exporter.export(project) == path.read_bytes()


@pytest.mark.parametrize("text", ["+3", "−3", "-3", "23.1", "23,1", "22%"])
def test_literal_result_patterns(text: str) -> None:
    """Reject signed, decimal and percentage literals in either language."""
    assert LITERAL_RESULT.search(text)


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
    expected = {"edition.json", "figures.json", "results.json"}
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


def test_rec_transfer_run() -> None:
    """The 20% band still crosses zero. The next 76 grid points exclude it."""
    web = ROOT / "projects/004-airbnb-rio-sp/web"
    records = _read(web / "results.json")["records"]
    assert records["sp_rec_transfer_first_margin"]["estimate"] == 20.5
    assert records["sp_rec_transfer_last_margin"]["estimate"] == 58
    assert [f["stem"] for f in _read(web / "edition.json")["figures"]] == [
        "01_rec_difference",
        "02_ladder",
        "03_shap_families",
    ]
