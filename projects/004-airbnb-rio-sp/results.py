"""Select the Airbnb results cited by the introduction and figure findings."""

import csv
from math import exp, isfinite
from pathlib import Path
from typing import Any

from export_results import csv_row, record
from export_results import source as row_source

CITY_KEYS = {"rio": "rio-de-janeiro", "sp": "são-paulo"}


def build_records(directory: Path) -> dict[str, Any]:
    """Read local SHAP magnitudes, transfer predictions and paired REC differences."""
    records = {}
    # The ladder identifies the test city, including for cross-city transfer.
    for train, test, rung in (("rio", "rio", 1), ("sp", "sp", 1), ("rio", "sp", 4)):
        design = "random" if train == test else "transfer"
        for model, name in (("lgbm", "LightGBM"), ("ridge", "ridge")):
            row, source = csv_row(
                directory / "ladder.csv",
                city=CITY_KEYS[test],
                model=model,
                rung=rung,
                metric="mdape",
            )
            records[f"{test}_{design}_{model}_mdape"] = record(
                100 * float(row["estimate"]),
                "percent",
                1,
                source,
                lower=100 * float(row["lower"]),
                upper=100 * float(row["upper"]),
                quantity="median absolute percentage error",
                model=name,
                train=CITY_KEYS[train],
                test=CITY_KEYS[test],
                validation=design,
            )

    other = {"rio": "sp", "sp": "rio"}
    for key, city in CITY_KEYS.items():
        row, source = csv_row(
            directory / "shap_importance.csv",
            model_city=city,
            evaluation_city=city,
            scope="family",
            family="structure",
        )
        records[f"{key}_structure_shap_factor"] = record(
            exp(float(row["estimate"])),
            "factor",
            2,
            source,
            lower=exp(float(row["lower"])),
            upper=exp(float(row["upper"])),
            quantity="exponential of the mean absolute SHAP contribution",
            family="structure",
            model="LightGBM",
            train=city,
            test=city,
        )
        row, source = csv_row(
            directory / "transfer.csv",
            source_city=CITY_KEYS[other[key]],
            target_city=city,
            model="lgbm",
            metric="level_log",
        )
        records[f"{key}_transfer_ratio"] = record(
            exp(float(row["estimate"])),
            "factor",
            2,
            source,
            lower=exp(float(row["lower"])),
            upper=exp(float(row["upper"])),
            quantity="median ratio of predicted price to listed price",
            model="LightGBM",
            train=CITY_KEYS[other[key]],
            test=city,
            validation="transfer",
        )
        row, source = csv_row(
            directory / "rec_differences.csv",
            city=city,
            model="lgbm",
            baseline_model="ridge",
            rung=1,
            margin=0.2,
        )
        records[f"{key}_rec_new_listing_difference"] = record(
            100 * float(row["estimate"]),
            "percentage_points",
            1,
            source,
            lower=100 * float(row["lower_95"]),
            upper=100 * float(row["upper_95"]),
            quantity="difference in share of predictions within the error margin",
            difference=True,
            model="LightGBM",
            baseline="ridge",
            train=city,
            test=city,
            validation="random",
            margin=float(row["margin"]),
            interval="95% simultaneous",
        )
        if key == "rio":
            records["rec_error_margin"] = record(
                100 * float(row["margin"]),
                "percent",
                0,
                source,
                quantity="absolute percentage error margin marked on the REC figure",
            )
    records.update(_transfer_margins(directory / "rec_differences.csv"))
    return records


def _transfer_margins(path: Path) -> dict[str, Any]:
    """Follow the simultaneous band from 20% to its first return to zero."""
    selector = {
        "city": CITY_KEYS["sp"],
        "model": "lgbm",
        "baseline_model": "ridge",
        "rung": "4",
    }
    with path.open(encoding="utf-8", newline="") as stream:
        rows = sorted(
            (float(row["margin"]), float(row["upper_95"]))
            for row in csv.DictReader(stream)
            if selector.items() <= row.items() and float(row["margin"]) >= 0.2
        )
    if not rows or rows[0][0] != 0.2 or not isfinite(rows[0][1]) or rows[0][1] < 0:
        raise ValueError("Expected the upper band to reach zero at 20%")
    run = []
    for step, (margin, upper) in enumerate(rows[1:], start=41):
        if margin != step / 200 or not isfinite(upper):
            raise ValueError("Expected a finite upper band every 0.5 percentage points")
        if upper >= 0:
            break
        run.append(margin)
    else:
        raise ValueError("Missing the end of the negative REC run")
    if not run:
        raise ValueError("Expected a negative upper band immediately above 20%")
    return {
        f"sp_rec_transfer_{end}_margin": record(
            round(100 * margin, 1),
            "percent",
            0 if round(100 * margin, 1).is_integer() else 1,
            row_source(path, {**selector, "margin": margin}),
            quantity=f"{end} margin in the run above 20% with upper_95 below zero",
            train=CITY_KEYS["rio"],
            test=CITY_KEYS["sp"],
            interval="95% simultaneous",
        )
        for end, margin in (("first", run[0]), ("last", run[-1]))
    }
