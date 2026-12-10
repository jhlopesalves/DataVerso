"""Fit and summarise models of nightly Airbnb prices with the locked environment."""

import argparse
from importlib.metadata import version
from time import perf_counter

from analysis.features import MIN_SHARE, NEARBY_RADIUS_KM
from analysis.fit import FitPlan, prediction_cache, prepare_fit_data, run_fits
from analysis.models import LGBM_PARAMETERS, RIDGE_ALPHAS
from analysis.study import (
    BLAS_THREADS,
    FOLDS,
    LIGHTGBM_THREADS,
    PROCESSED_DIR,
    RESULTS_DIR,
    RUNGS,
    SEEDS,
    file_sha256,
    write_manifest,
)


def fit() -> None:
    """Construct the feature audit, fit the validation ladder and record provenance."""
    started = perf_counter()
    data = prepare_fit_data()
    print(f"Feature preparation: {perf_counter() - started:.2f} s", flush=True)
    kept = data.amenity_table.loc[data.amenity_table["kept"], "family"].nunique()
    print(f"Kept amenity families: {kept}", flush=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    data.feature_table.to_csv(RESULTS_DIR / "features.csv", index=False)
    data.amenity_table.to_csv(RESULTS_DIR / "amenity_families.csv", index=False)
    cache = prediction_cache()
    print(f"Prediction cache: {cache}", flush=True)
    folds = run_fits(data, FitPlan(), cache)
    folds.to_csv(RESULTS_DIR / "folds.csv", index=False)
    write_manifest(
        RESULTS_DIR / "analysis_manifest.json",
        {
            "input_sha256": {
                name: file_sha256(PROCESSED_DIR / name)
                for name in ("listings.parquet", "amenities.parquet")
            },
            "prediction_cache_key": cache.name,
            "versions": {
                name: version(name)
                for name in ("numpy", "pandas", "scikit-learn", "lightgbm")
            },
            "target": "log(price_brl)",
            "min_share": MIN_SHARE,
            "nearby_radius_km": NEARBY_RADIUS_KM,
            "rungs": RUNGS,
            "folds": FOLDS,
            "fold_shuffle": True,
            "seeds": SEEDS,
            "ridge": {
                "alphas": RIDGE_ALPHAS.tolist(),
                "numeric": "training median, missing indicators, StandardScaler",
                "categorical": "one-hot, ignore unknown",
            },
            "lgbm": LGBM_PARAMETERS,
            "lgbm_coords": "lgbm plus latitude and longitude, rungs 1 to 3",
            "threads": {"lightgbm": LIGHTGBM_THREADS, "blas": BLAS_THREADS},
        },
    )


def main() -> None:
    """Run the selected reproducible analysis stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["fit", "summarise", "sensitivity", "interpret"]
    )
    args = parser.parse_args()
    start = perf_counter()
    if args.stage == "fit":
        fit()
    elif args.stage == "summarise":
        from analysis.summarise import summarise

        summarise()
    elif args.stage == "sensitivity":
        from analysis.sensitivity import sensitivity

        sensitivity()
    else:
        from analysis.interpret import interpret

        interpret()
    print(f"Actual {args.stage} runtime: {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
