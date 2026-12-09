"""Refit LightGBM under fixed price, radius and fold-count variants."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd

from analysis.features import (
    NEARBY_RADIUS_KM,
    PreparedData,
    nearby_listings,
    prepare_data,
)
from analysis.fit import FitPlan, prediction_cache, run_fits
from analysis.study import FOLDS, RESULTS_DIR, SEEDS, write_manifest
from analysis.summarise import evaluate_city, metric_table, read_predictions

# Assess both price tails symmetrically without changing the headline sample.
PRICE_TAIL = 0.005
# Halve and double the spatial scale while retaining the same covariate population.
ALTERNATIVE_RADII_KM = (0.5, 2.0)
ALTERNATIVE_FOLDS = 10
SENSITIVITY_SEED = SEEDS[0]


def price_trim(data: PreparedData) -> tuple[PreparedData, dict[str, dict[str, float]]]:
    """Restrict training and evaluation to each city's central price range.

    Feature definitions and nearby listing counts still describe the snapshot's
    retained covariate population. Only the set of outcomes used in the fits
    and their evaluation changes.
    """
    groups = data.listings.groupby("city")["price_brl"]
    bounds = groups.quantile(np.array([PRICE_TAIL, 1 - PRICE_TAIL])).unstack()
    lower = data.listings["city"].map(bounds[PRICE_TAIL])
    upper = data.listings["city"].map(bounds[1 - PRICE_TAIL])
    keep = data.listings["price_brl"].between(lower, upper)
    trimmed = replace(
        data, listings=data.listings.loc[keep], predictors=data.predictors.loc[keep]
    )
    thresholds = {
        str(city): {"lower_brl": float(row.iloc[0]), "upper_brl": float(row.iloc[1])}
        for city, row in bounds.iterrows()
    }
    return trimmed, thresholds


def sensitivity_inputs() -> tuple[
    list[tuple[FitPlan, PreparedData, str, float]], dict[str, dict[str, float]]
]:
    """Prepare the immutable fitted population and radius for each variant."""
    base = prepare_data()
    trimmed, thresholds = price_trim(base)
    common = FitPlan(seeds=(SENSITIVITY_SEED,), models=("lgbm",))
    variants = [
        (
            replace(common, name=f"price-tails-{PRICE_TAIL:g}"),
            trimmed,
            "price_tails",
            NEARBY_RADIUS_KM,
        )
    ]
    for radius in ALTERNATIVE_RADII_KM:
        predictors = base.predictors.assign(
            nearby_listings=nearby_listings(base.listings, radius)
        )
        variants.append(
            (
                replace(common, name=f"radius-{radius:g}km", rungs=(3,)),
                replace(base, predictors=predictors),
                f"radius_{radius:g}km",
                radius,
            )
        )
    variants.append(
        (
            replace(common, name="ten-folds", folds=ALTERNATIVE_FOLDS, rungs=(3,)),
            base,
            "ten_folds",
            NEARBY_RADIUS_KM,
        )
    )
    return variants, thresholds


def sensitivity() -> None:
    """Write one-seed LightGBM metrics for every predeclared sensitivity variant."""
    variants, thresholds = sensitivity_inputs()
    cache = prediction_cache()
    frames = []
    print("Sensitivity stages report per-variant fitting projections.", flush=True)
    for plan, data, variant, radius in variants:
        run_fits(data, plan, cache)
        for city, sample in data.listings.groupby("city", sort=True):
            predictions = read_predictions(sample, str(city), plan, cache)
            summary = evaluate_city(sample, predictions, report_transfer=False)
            metrics = metric_table(str(city), summary)
            frames.append(
                metrics.assign(
                    variant=variant,
                    radius_km=radius,
                    splits=np.where(metrics["rung"].eq(4), 1, plan.folds),
                    evaluation_listings=len(sample),
                    seed=SENSITIVITY_SEED,
                )
            )
    pd.concat(frames, ignore_index=True).to_csv(
        RESULTS_DIR / "sensitivity.csv", index=False
    )
    path = RESULTS_DIR / "analysis_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["sensitivity"] = {
        "seed": SENSITIVITY_SEED,
        "model": "lgbm",
        "price_tail": PRICE_TAIL,
        "price_thresholds": thresholds,
        "radii_km": ALTERNATIVE_RADII_KM,
        "folds": [FOLDS, ALTERNATIVE_FOLDS],
        "price_tail_covariates": "feature definitions and nearby counts fixed",
    }
    write_manifest(path, manifest)
