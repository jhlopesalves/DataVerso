"""Select the Belo Horizonte results cited by the figure findings."""

import json
from pathlib import Path
from typing import Any

from export_results import record


def build_records(directory: Path) -> dict[str, Any]:
    """Read the unrounded statistics recomputed from the notebook."""
    file = directory / "figure_statistics.json"
    values = json.loads(file.read_text(encoding="utf-8"))
    index = values["index"]
    name = f"results/{file.name}"
    return {
        "map_top_band_edge": record(
            values["map"]["upper_quintile_edge"],
            "brl_per_m2",
            -2,
            f"{name}, map.upper_quintile_edge",
            quantity="80th percentile of declared price per square metre",
            population="geocoded apartment sales in Belo Horizonte",
            year=values["map"]["year"],
        ),
        "distance_median_relative_difference": record(
            100 * values["distance"]["relative_difference"],
            "percent",
            0,
            f"{name}, distance.relative_difference",
            quantity="relative difference in median real declared price per m²",
            population="geocoded apartment sales in Belo Horizonte",
            period=[2022, 2025],
            band_km=[1, 2],
            reference_band_km=[0, 1],
        ),
        **{
            f"adjusted_tax_base_index_{year}": record(
                index[year],
                "index_points",
                0,
                f"{name}, index.{year}",
                lower=index["2025_lower"] if year == "2025" else None,
                upper=index["2025_upper"] if year == "2025" else None,
                quantity="hedonic index of the real ITBI tax base per square metre",
                base_year=2016,
                year=int(year),
            )
            for year in ("2022", "2025")
        },
        "raw_tax_base_index_2025": record(
            index["2025_raw_average"],
            "index_points",
            0,
            f"{name}, index.2025_raw_average",
            quantity="indexed geometric mean of the real ITBI tax base per m²",
            base_year=2016,
            year=2025,
        ),
        "exact_round_price_share": record(
            100 * values["bunching"]["exact_share"],
            "percent",
            0,
            f"{name}, bunching.exact_share",
            quantity="share of exact multiples of the round price step",
            period=[2023, 2025],
            step_brl=50000,
            range_brl=[55000, 1045000],
            range_upper_inclusive=False,
        ),
        "round_million_bin_factor": record(
            values["bunching"]["factor_1m"],
            "factor",
            0,
            f"{name}, bunching.factor_1m",
            quantity="ratio of observed to fitted sales counts",
            period=[2023, 2025],
            bin_centre_brl=1000000,
            bin_width_brl=10000,
        ),
    }
