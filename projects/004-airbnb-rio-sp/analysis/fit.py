"""Fit and cache complete out-of-fold prediction sets for the validation ladder."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import GroupKFold, KFold  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

from analysis.features import COORDINATES, PreparedData, prepare_data
from analysis.models import MODELS, fit_predict
from analysis.study import (
    BLAS_THREADS,
    CACHE_DIR,
    FOLDS,
    GROUPS,
    KEYS,
    PROCESSED_DIR,
    PROJECT_DIR,
    RUNGS,
    SEEDS,
    file_sha256,
)


@dataclass(frozen=True)
class FitPlan:
    """Define the folds, seeds and learners for one feature and population variant."""

    name: str = "main"
    rungs: tuple[int, ...] = tuple(RUNGS)
    seeds: tuple[int, ...] = SEEDS
    models: tuple[str, ...] = MODELS
    folds: int = FOLDS


@dataclass
class FitTiming:
    """Track model wall times in the current process for the first-fit projection."""

    total_fits: dict[str, int]
    observed_seconds: dict[str, float] = field(default_factory=dict)

    def record(self, model: str, seconds: float) -> None:
        """Print a projection when the first fit of a learner finishes."""
        key = "lightgbm" if model.startswith("lgbm") else model
        if key in self.observed_seconds:
            return
        self.observed_seconds[key] = seconds
        projection = sum(
            count * self.observed_seconds.get(learner, seconds)
            for learner, count in self.total_fits.items()
        )
        print(
            f"First {key} fit: {seconds:.2f} s. "
            f"Projected total fitting time: {projection / 60:.2f} min "
            f"({sum(self.total_fits.values())} fits, excludes feature preparation).",
            flush=True,
        )


def prepare_fit_data() -> PreparedData:
    """Prepare features in the established order used by the fitted models."""
    data = prepare_data()
    # LightGBM subsamples features by position. Keep the original position of
    # minimum_stay even though it now belongs to the calendar in the audit.
    columns = list(data.predictors.columns)
    columns.remove("minimum_stay")
    columns.insert(columns.index("bathrooms") + 1, "minimum_stay")
    feature_order = [*columns, *COORDINATES]
    return replace(
        data,
        predictors=data.predictors.loc[:, columns],
        feature_table=(
            data.feature_table.set_index("feature").loc[feature_order].reset_index()
        ),
    )


def prediction_cache() -> Path:
    """Key predictions by the build inputs, code and locked environment."""
    files = [
        PROCESSED_DIR / "listings.parquet",
        PROCESSED_DIR / "amenities.parquet",
        PROJECT_DIR / "uv.lock",
        *(
            Path(__file__).with_name(name)
            for name in ("features.py", "models.py", "study.py", "fit.py")
        ),
    ]
    hashes = {file.name: file_sha256(file) for file in files}
    key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return CACHE_DIR / key


def prediction_path(
    cache: Path, plan: FitPlan, city: str, rung: int, seed: int, model: str
) -> Path:
    """Identify one complete evaluation set within a fitting configuration."""
    variant = f"{plan.name}-folds-{plan.folds}"
    return cache / variant / city / f"{model}-rung-{rung}-seed-{seed}.parquet"


def models_on_rung(plan: FitPlan, rung: int) -> tuple[str, ...]:
    """Use coordinates within cities only."""
    return tuple(model for model in plan.models if rung != 4 or model != "lgbm_coords")


def test_splits(
    listings: pd.DataFrame, city: str, rung: int, seed: int, n_splits: int
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Yield positional train/test indices for the target city and held-out unit."""
    in_city = listings["city"].eq(city).to_numpy(dtype=bool)
    sample = np.flatnonzero(in_city)
    if rung == 4:
        yield np.flatnonzero(~in_city), sample
    elif rung == 1:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for train, test in splitter.split(sample):
            yield sample[train], sample[test]
    else:
        groups = listings[GROUPS[rung]].iloc[sample]
        splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for train, test in splitter.split(sample, groups=groups):
            yield sample[train], sample[test]


def _save_predictions(path: Path, predictions: pd.DataFrame) -> None:
    """Publish a file only when all folds in it have been written successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".prediction-") as staging:
        temporary = Path(staging) / path.name
        predictions.to_parquet(temporary, index=False)
        temporary.replace(path)


def run_fits(data: PreparedData, plan: FitPlan, cache: Path) -> pd.DataFrame:
    """Fit missing cached files and return test-fold sizes and composition."""
    cities = sorted(str(city) for city in data.listings["city"].unique())
    jobs = {"ridge": 0, "lightgbm": 0}
    for city in cities:
        for seed in plan.seeds:
            for rung in plan.rungs:
                for model in models_on_rung(plan, rung):
                    if not prediction_path(
                        cache, plan, city, rung, seed, model
                    ).exists():
                        key = "lightgbm" if model.startswith("lgbm") else model
                        jobs[key] += plan.folds if rung != 4 else 1
    timing = FitTiming(jobs)
    records = []
    with_coords = pd.concat(
        [data.predictors, data.listings[COORDINATES].astype("float64")], axis="columns"
    )
    target = data.listings["log_price"].to_numpy(dtype=np.float64)
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        for city in cities:
            for rung in plan.rungs:
                for seed in plan.seeds:
                    splits = list(
                        test_splits(data.listings, city, rung, seed, plan.folds)
                    )
                    for fold, (_, test) in enumerate(splits, start=1):
                        neighbourhood = None
                        share = None
                        if rung == 3:
                            counts = (
                                data.listings["neighbourhood_cleansed"]
                                .iloc[test]
                                .value_counts()
                                .sort_index()
                                .sort_values(ascending=False, kind="stable")
                            )
                            neighbourhood = counts.index[0]
                            share = counts.iloc[0] / len(test)
                        records.append(
                            {
                                "city": city,
                                "rung": rung,
                                "seed": seed,
                                "fold": fold,
                                "test_listings": len(test),
                                "largest_neighbourhood": neighbourhood,
                                "largest_neighbourhood_share": share,
                            }
                        )
                    for model in models_on_rung(plan, rung):
                        path = prediction_path(cache, plan, city, rung, seed, model)
                        if path.is_file():
                            print(
                                f"Cached {plan.name} {city} {model} "
                                f"rung {rung} seed {seed}",
                                flush=True,
                            )
                            continue
                        started = perf_counter()
                        features = (
                            with_coords if model == "lgbm_coords" else data.predictors
                        )
                        tests = []
                        for fold, (train, test) in enumerate(splits, start=1):
                            start = perf_counter()
                            predictions = fit_predict(
                                model,
                                seed,
                                features.iloc[train],
                                target[train],
                                features.iloc[test],
                            )
                            timing.record(model, perf_counter() - start)
                            tests.append(
                                data.listings.iloc[test][KEYS].assign(
                                    model=model,
                                    rung=rung,
                                    seed=seed,
                                    fold=fold,
                                    prediction=predictions,
                                )
                            )
                        _save_predictions(path, pd.concat(tests, ignore_index=True))
                        elapsed = perf_counter() - started
                        print(
                            f"Saved {plan.name} {city} {model} rung {rung} seed {seed} "
                            f"({elapsed:.2f} s)",
                            flush=True,
                        )
    return pd.DataFrame(records)
