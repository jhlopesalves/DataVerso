"""Generate schema 1 result records for the DataVerso website."""

import argparse
import csv
import json
import runpy
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def record(
    estimate: float,
    unit: str,
    decimals: int,
    source: str,
    *,
    lower: float | None = None,
    upper: float | None = None,
    **description: Any,
) -> dict[str, Any]:
    """Describe an estimate and its source without applying display rounding."""
    return {
        **description,
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "unit": unit,
        "decimals": decimals,
        "source": source,
    }


def one_row(rows: Iterable[dict[str, Any]], selector: dict[str, Any]) -> dict[str, Any]:
    """Select exactly one matching result row, not the first of several."""
    matches = [
        row for row in rows if all(row[key] == value for key, value in selector.items())
    ]
    if len(matches) != 1:
        raise ValueError(f"{selector}: expected one row, found {len(matches)}")
    return matches[0]


def csv_row(file: Path, **selector: str | float) -> tuple[dict[str, str], str]:
    """Return a row and a reproducible description of its location."""
    keys = {key: str(value) for key, value in selector.items()}
    with file.open(encoding="utf-8", newline="") as stream:
        row = one_row(csv.DictReader(stream), keys)
    return row, source(file, keys)


def source(file: Path, selector: dict[str, Any]) -> str:
    """Identify a source file and the keys selecting a row."""
    return f"results/{file.name}, " + "; ".join(
        f"{key}={value}" for key, value in selector.items()
    )


def export(project: Path) -> bytes:
    """Load an edition's generator and return its canonical JSON bytes."""
    project = project.resolve()
    edition = project.name.split("-", 1)[0]
    generator = runpy.run_path(str(project / "results.py"))
    payload = {
        "schema": 1,
        "edition": edition,
        "records": generator["build_records"](project / "results"),
    }
    return (
        json.dumps(
            payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def main() -> None:
    """Regenerate all catalogue editions, or one edition by number."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", nargs="?")
    args = parser.parse_args()
    entries = json.loads((ROOT / "catalogue.json").read_text())["editions"]
    selected = [e for e in entries if args.edition in (None, e["edition"])]
    if not selected:
        parser.error(f"Unknown edition: {args.edition}")
    for entry in selected:
        project = ROOT / entry["dir"]
        (project / "web/results.json").write_bytes(export(project))
        print(f"{entry['edition']}: wrote web/results.json")


if __name__ == "__main__":
    main()
