"""Select the domestic delay results cited by the flight clock finding."""

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from export_results import one_row, record, source


def build_records(directory: Path) -> dict[str, Any]:
    """Read observed and model-adjusted proportions with their bounds."""
    observed = directory / "share_late_by_hour.parquet"
    adjusted = directory / "adjusted_share_by_hour.parquet"
    rows = pq.read_table(observed).to_pylist()
    adjusted_rows = pq.read_table(adjusted).to_pylist()
    records = {}
    for hour in (5, 22):
        row = one_row(rows, {"hour": hour})
        records[f"observed_late_hour_{hour:02}"] = record(
            100 * row["share_late"],
            "percent",
            1,
            source(observed, {"hour": hour}),
            lower=100 * row["bootstrap_lower"],
            upper=100 * row["bootstrap_upper"],
            quantity="observed share of domestic departures more than 15 minutes late",
            scheduled_hour=hour,
            time_zone="America/Sao_Paulo",
            year=2025,
        )
    row = one_row(adjusted_rows, {"hour": 22})
    records["adjusted_late_hour_22"] = record(
        100 * row["adjusted_share_late"],
        "percent",
        1,
        source(adjusted, {"hour": 22}),
        lower=100 * row["adjusted_lower"],
        upper=100 * row["adjusted_upper"],
        quantity="adjusted share of domestic departures more than 15 minutes late",
        scheduled_hour=22,
        time_zone="America/Sao_Paulo",
        year=2025,
        adjusted_for=["origin airport", "airline", "month", "weekday"],
    )
    return records
