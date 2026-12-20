"""Select the census results cited by the first-name figure findings."""

from pathlib import Path
from typing import Any

from export_results import csv_row, record


def build_records(directory: Path) -> dict[str, Any]:
    """Read the exact census estimates and group size from the results tables."""
    records = {}
    for decade, pattern, sex in (
        (1950, "any_feature", "all"),
        (2000, "any_feature", "all"),
        (1980, "ends_with_son", "m"),
        (2010, "doubled_letters", "f"),
    ):
        row, source = csv_row(
            directory / "spelling_by_decade.csv",
            decade=decade,
            pattern=pattern,
            sex_class=sex,
        )
        records[f"spelling_{pattern}_{decade}_{sex}"] = record(
            100 * float(row["share"]),
            "percent",
            0,
            source,
            quantity="share of listed people whose first name matches the pattern",
            pattern=pattern,
            birth_decade=decade,
            sex_class=sex,
        )
    for sex in ("f", "m"):
        for decade in (1950, 1990, 2020):
            row, source = csv_row(
                directory / "concentration_by_sex_class.csv",
                decade=decade,
                sex_class=sex,
            )
            records[f"top_ten_{sex}_{decade}"] = record(
                100 * float(row["top10_share"]),
                "percent",
                0,
                source,
                quantity="share of listed people with one of the ten commonest names",
                birth_decade=decade,
                sex_class=sex,
            )
    for name, decade in (("jessica", 1990), ("gael", 2020)):
        row, source = csv_row(
            directory / "peak_distinctive_names.csv",
            decade=decade,
            rank=1,
            name=name,
        )
        records[f"{name}_peak_share"] = record(
            100 * float(row["share_born_at_peak"]),
            "percent",
            0,
            source,
            quantity="share of listed bearers born in the peak decade",
            name=name,
            birth_decade=decade,
        )
    row, source = csv_row(
        directory / "life_cycle_robustness.csv",
        comparison="resolution",
        k=6,
    )
    records["comeback_group_size"] = record(
        int(row["comeback_size"]),
        "count",
        0,
        source,
        quantity="number of distinct first names in the comeback group",
        clusters=6,
    )
    return records
