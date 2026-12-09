"""Attribute the final city models' predictions to features and feature families.

Everything here describes fitted LightGBM models of asking prices. Contributions,
premiums, accumulated local effects and permutation losses are associations the
models learnt. None of them says what changing a feature would do to a price.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from lightgbm import Booster, LGBMRegressor
from numpy.typing import NDArray

from analysis.bootstrap import Floats, interval
from analysis.features import (
    CATEGORICAL,
    FEATURE_FAMILIES,
    LOG_COUNTS,
    PreparedData,
)
from analysis.fit import prediction_cache, prepare_fit_data, test_splits
from analysis.models import LGBM_PARAMETERS
from analysis.study import (
    FOLDS,
    KEYS,
    LIGHTGBM_THREADS,
    RESULTS_DIR,
    SEEDS,
    write_manifest,
)
from analysis.summarise import replicate_weights

# TreeSHAP is exact, so contributions plus the expected value must reproduce each
# raw prediction up to floating-point rounding.
ADDITIVITY_TOLERANCE = 1e-6
SHAP_SAMPLE_SIZE = 250
# Fix the seed to make the figure reproducible.
SHAP_SAMPLE_SEED = 5_004
DEPENDENCE_FEATURES = (
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_stay",
    "nearby_listings",
    "number_of_reviews",
    "review_scores_rating",
    "availability_365",
    "calculated_host_listings_count",
)
# features.py stores these counts as log1p. Dependence reports them as counts.
LOG1P_FEATURES = (*LOG_COUNTS, *FEATURE_FAMILIES["nearby listings"])
# Whole-number features with at most this many distinct values are summarised
# value by value, which covers the guest, bedroom and bed counts. Counts with
# hundreds of values would leave most values with a handful of listings.
VALUE_LEVELS = 50
# Deciles of the pooled two-city distribution give both cities the same bins.
DEPENDENCE_BINS = 10
# The median and the central 80% of the contributions within each bin.
DEPENDENCE_QUANTILES = (0.1, 0.5, 0.9)
# Transfer attribution itemises the features on which the two models disagree
# most and pools the rest, so the itemised parts still add up.
TOP_FEATURES = 15
OTHER_FEATURES = "other features"
# Permutation importance refits LightGBM on unseen neighbourhoods with one seed.
PERMUTATION_RUNG = 3
PERMUTATION_MODEL_SEED = SEEDS[0]
PERMUTATION_REPEATS = 5
# Fixed so that the permuted rows are reproducible.
SHUFFLE_SEED = 4_004
ALE_FEATURES = ("accommodates", "bedrooms", "beds", "bathrooms")
# ALE and median contributions are compared across the central 80% of a feature.
ALE_RANGE = (0.1, 0.9)

# Every interval reports the estimate and the two 95% percentile limits.
LIMITS = ("estimate", "lower", "upper")

type Statistic = Callable[[Floats], Floats]


@dataclass(frozen=True)
class Attribution:
    """Seed-averaged contributions of one city's models on one city's listings.

    TreeSHAP values are additive in the model output. The seed average of each
    listing's contributions is therefore exactly the SHAP decomposition of the
    seed-averaged prediction, with the seed-averaged expected value as its base.
    """

    contributions: pd.DataFrame
    expected_value: float

    @classmethod
    def from_seeds(cls, values: list[Floats], frame: pd.DataFrame) -> Attribution:
        """Average per-seed contributions whose last column is the expected value."""
        mean = np.mean(values, axis=0)
        return cls(
            pd.DataFrame(mean[:, :-1], index=frame.index, columns=frame.columns),
            float(mean[0, -1]),
        )

    @property
    def prediction(self) -> Floats:
        """Rebuild the seed-averaged raw prediction from its decomposition."""
        return self.expected_value + self.contributions.sum(axis=1).to_numpy()


def interpret_cache() -> Path:
    """Key the final models by the same inputs, code and environment as the ladder."""
    return prediction_cache() / "interpret"


def _publish(path: Path, write: Callable[[Path], object]) -> None:
    """Move a file into the cache only after it has been written completely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".interpret-") as staging:
        temporary = Path(staging) / path.name
        write(temporary)
        temporary.replace(path)


def city_rows(data: PreparedData) -> dict[str, NDArray[np.intp]]:
    """Return each city's listing positions in the order the ladder used them."""
    return {
        str(city): np.flatnonzero(data.listings["city"].eq(city))
        for city in sorted(data.listings["city"].unique())
    }


def final_models(data: PreparedData, cache: Path) -> dict[str, list[Booster]]:
    """Fit or load LightGBM on all of each city, once per seed.

    The rows, features, parameters and seeds are those of rung 4's training side,
    so a city's final model is the model that rung 4 transferred to the other city.
    """
    target = data.listings["log_price"].to_numpy(dtype=np.float64)
    boosters: dict[str, list[Booster]] = {}
    for city, rows in city_rows(data).items():
        boosters[city] = []
        for seed in SEEDS:
            path = cache / "models" / f"{city}-seed-{seed}.txt"
            if not path.is_file():
                started = perf_counter()
                model = LGBMRegressor(
                    **LGBM_PARAMETERS, random_state=seed, n_jobs=LIGHTGBM_THREADS
                )
                model.fit(data.predictors.iloc[rows], target[rows])
                _publish(path, model.booster_.save_model)
                elapsed = perf_counter() - started
                print(f"Fitted final {city} seed {seed} ({elapsed:.2f} s)", flush=True)
            boosters[city].append(Booster(model_file=path))
    return boosters


def predict_mean(boosters: list[Booster], frame: pd.DataFrame) -> Floats:
    """Average the raw log-price predictions of one city's seed models."""
    return np.mean(
        [
            np.asarray(
                booster.predict(frame, num_threads=LIGHTGBM_THREADS), dtype=np.float64
            )
            for booster in boosters
        ],
        axis=0,
    )


def tree_shap(booster: Booster, frame: pd.DataFrame) -> tuple[Floats, float]:
    """Return exact path-dependent TreeSHAP values and their additivity gap.

    The last column holds the model's expected value. The gap is the largest
    absolute difference between a listing's contributions plus the expected value
    and its raw prediction.
    """
    values = np.asarray(
        booster.predict(frame, pred_contrib=True, num_threads=LIGHTGBM_THREADS),
        dtype=np.float64,
    )
    prediction = np.asarray(
        booster.predict(frame, num_threads=LIGHTGBM_THREADS), dtype=np.float64
    )
    gap = float(np.abs(values.sum(axis=1) - prediction).max())
    if gap > ADDITIVITY_TOLERANCE:
        raise ValueError(f"TreeSHAP additivity gap {gap:.2e} exceeds the tolerance")
    return values, gap


def contribution_path(cache: Path, model_city: str, evaluation_city: str) -> Path:
    """Identify the seed-averaged contributions of one model city on one city."""
    return cache / "contributions" / f"{model_city}-on-{evaluation_city}.parquet"


def city_attributions(
    data: PreparedData, boosters: dict[str, list[Booster]], cache: Path
) -> dict[tuple[str, str], Attribution]:
    """Attribute every city model's predictions on every city's listings.

    Contributions are stored as float32 in the ignored cache. Summaries read them
    back, so a cached and a fresh run use the same values.
    """
    rows = city_rows(data)
    # Complete one evaluation city at a time, as its summaries need both models.
    pairs = [(model, evaluation) for evaluation in rows for model in rows]
    pending = [pair for pair in pairs if not contribution_path(cache, *pair).is_file()]
    pending_rows = sum(len(rows[evaluation]) for _, evaluation in pending) * len(SEEDS)
    timed = False
    attributions = {}
    for model_city, evaluation_city in pairs:
        path = contribution_path(cache, model_city, evaluation_city)
        frame = data.predictors.iloc[rows[evaluation_city]]
        if not path.is_file():
            values = []
            for seed, booster in zip(SEEDS, boosters[model_city], strict=True):
                started = perf_counter()
                seed_values, gap = tree_shap(booster, frame)
                elapsed = perf_counter() - started
                if not timed:
                    timed = True
                    projected = elapsed / len(frame) * pending_rows
                    print(
                        f"First pred_contrib call: {elapsed:.2f} s for {len(frame)} "
                        f"listings. Projected total: {projected / 60:.2f} min "
                        f"({len(pending) * len(SEEDS)} calls)",
                        flush=True,
                    )
                print(
                    f"Additivity {model_city} seed {seed} on {evaluation_city}: "
                    f"max |difference| {gap:.2e} ({elapsed:.2f} s)",
                    flush=True,
                )
                values.append(seed_values)
            fresh = Attribution.from_seeds(values, frame)
            stored = pd.concat(
                [
                    data.listings.iloc[rows[evaluation_city]][KEYS],
                    fresh.contributions.astype(np.float32),
                ],
                axis="columns",
            ).assign(expected_value=np.float32(fresh.expected_value))
            _publish(path, partial(stored.to_parquet, index=False, compression="zstd"))
        table = pd.read_parquet(path).set_index(frame.index)
        attributions[(model_city, evaluation_city)] = Attribution(
            table[frame.columns].astype(np.float64),
            float(table["expected_value"].iloc[0]),
        )
    return attributions


def bootstrap_statistics(
    sample: pd.DataFrame, statistics: dict[str, Statistic]
) -> dict[str, Floats]:
    """Evaluate statistics of the listing weights on a city and its resamples.

    The resamples are those of every other table for the same evaluation city,
    with the models held fixed. Each result has one row per replicate, the first
    being the original sample.
    """
    draws: dict[str, list[Floats]] = {name: [] for name in statistics}
    for weights in replicate_weights(sample):
        block = weights.astype(np.float64)
        for name, statistic in statistics.items():
            draws[name].append(statistic(block))
    return {name: np.concatenate(values) for name, values in draws.items()}


def weighted_means(weights: Floats, values: Floats) -> Floats:
    """Return the weighted mean of each column for each row of weights."""
    return (weights @ values) / weights.sum(axis=1, keepdims=True)


def group_mean_differences(weights: Floats, values: Floats, flags: Floats) -> Floats:
    """Return each column's weighted mean among flagged listings minus the rest's.

    A replicate that leaves no weight on one side of a column is undefined (NaN).
    """
    weight_in = weights @ flags
    sum_in = weights @ (values * flags)
    weight_out = weights.sum(axis=1, keepdims=True) - weight_in
    with np.errstate(divide="ignore", invalid="ignore"):
        return sum_in / weight_in - (weights @ values - sum_in) / weight_out


def group_means(weights: Floats, values: Floats, flags: Floats) -> Floats:
    """Return each column's weighted mean among its flagged listings, NaN if none."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (weights @ (values * flags)) / (weights @ flags)


def variance_shares(weights: Floats, parts: Floats, total: Floats) -> Floats:
    """Return each part's weighted covariance with the total over its variance.

    When the parts sum to the total up to a constant, the shares sum to one.
    Centring at the unweighted means first keeps the subtractions small.
    """
    parts = parts - parts.mean(axis=0)
    centred = (total - total.mean())[:, None]
    weight = weights.sum(axis=1, keepdims=True)
    part_means = (weights @ parts) / weight
    total_mean = (weights @ centred) / weight
    covariance = (weights @ (parts * centred)) / weight - part_means * total_mean
    variance = (weights @ np.square(centred)) / weight - np.square(total_mean)
    return covariance / variance


def interval_fields(
    values: Floats, prefix: str = "", *, percentages: bool = True
) -> dict[str, float]:
    """Return the estimate and 95% limits, with percentages for log points.

    Replicates in which a statistic is undefined are left out of the limits.
    """
    limits = dict(zip(LIMITS, interval(values[np.isfinite(values)]), strict=True))
    fields = {f"{prefix}{name}": value for name, value in limits.items()}
    if percentages:
        fields |= {
            f"{prefix}{name}_pct": float(np.expm1(value))
            for name, value in limits.items()
        }
    return fields


def limit_columns(prefix: str = "", *, percentages: bool = True) -> list[str]:
    """Name the columns that `interval_fields` writes, in order."""
    names = [f"{prefix}{name}" for name in LIMITS]
    return names + [f"{name}_pct" for name in names] if percentages else names


def group_sums(contributions: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Sum each listing's feature contributions within groups of features."""
    return contributions.T.groupby(groups, sort=False).sum().T


def importance(
    sample: pd.DataFrame, attribution: Attribution, families: pd.Series
) -> pd.DataFrame:
    """Measure the mean absolute contribution of every family and feature.

    A family's contribution is the sum of its features' contributions, so the
    family can attribute less than its features do when they offset each other.
    """
    magnitudes = pd.concat(
        [group_sums(attribution.contributions, families), attribution.contributions],
        axis="columns",
    ).abs()
    draws = bootstrap_statistics(
        sample, {"mean": partial(weighted_means, values=magnitudes.to_numpy())}
    )["mean"]
    family_count = families.nunique()
    return pd.DataFrame(
        [
            {
                "scope": "family" if number < family_count else "feature",
                "name": name,
                **interval_fields(draws[:, number]),
            }
            for number, name in enumerate(magnitudes.columns)
        ]
    )


def premiums(
    sample: pd.DataFrame,
    frame: pd.DataFrame,
    attribution: Attribution,
    binary: list[str],
) -> pd.DataFrame:
    """Estimate binary features' attributed premiums and levels' mean contributions.

    A binary feature's premium is its mean contribution among listings with the
    feature minus the mean among listings without it. A level's value is the
    categorical feature's mean contribution among listings at that level.
    Replicates that drop every listing on one side are left out of the interval
    and counted.
    """
    flags = frame[binary].astype(np.float64)
    prevalence = flags.mean()
    varying = list(prevalence.index[(prevalence > 0) & (prevalence < 1)])
    levels = [
        (feature, str(level))
        for feature in CATEGORICAL
        for level in frame[feature].cat.categories
        if frame[feature].eq(level).any()
    ]
    level_flags: Floats = np.column_stack(
        [
            frame[feature].eq(level).to_numpy(dtype=np.float64)
            for feature, level in levels
        ]
    )
    level_values = np.column_stack(
        [attribution.contributions[feature].to_numpy() for feature, _ in levels]
    )
    draws = bootstrap_statistics(
        sample,
        {
            "binary": partial(
                group_mean_differences,
                values=attribution.contributions[varying].to_numpy(),
                flags=flags[varying].to_numpy(),
            ),
            "level": partial(group_means, values=level_values, flags=level_flags),
        },
    )
    records = []
    for number, feature in enumerate(varying):
        values = draws["binary"][:, number]
        records.append(
            {
                "kind": "binary",
                "feature": feature,
                "level": None,
                "listings": int(flags[feature].sum()),
                "prevalence": float(prevalence[feature]),
                **interval_fields(values),
                "undefined_replicates": int(np.isnan(values).sum()),
            }
        )
    for number, (feature, level) in enumerate(levels):
        values = draws["level"][:, number]
        records.append(
            {
                "kind": "level",
                "feature": feature,
                "level": level,
                "listings": int(level_flags[:, number].sum()),
                "prevalence": float(level_flags[:, number].mean()),
                **interval_fields(values),
                "undefined_replicates": int(np.isnan(values).sum()),
            }
        )
    return pd.DataFrame(records)


def disagreement_parts(
    source: Attribution, target: Attribution, groups: pd.Series
) -> tuple[float, pd.DataFrame]:
    """Split the source model's prediction minus the target model's by group.

    For every listing the base gap plus the group parts equals the disagreement
    exactly, because both decompositions are additive.
    """
    differences = source.contributions - target.contributions
    return source.expected_value - target.expected_value, group_sums(
        differences, groups
    )


def transfer_attribution(
    sample: pd.DataFrame,
    source: Attribution,
    target: Attribution,
    families: pd.Series,
) -> pd.DataFrame:
    """Decompose two city models' disagreement on the target city's listings.

    The disagreement is d = y_source - y_target, where y_target comes from the
    target city's own model fitted on all of the target city. It compares two
    models and is not the source model's error, which the ladder measured. For
    every listing d = (b_source - b_target) + sum_f (phi_f_source - phi_f_target),
    with b a model's expected value and phi_f a group's contribution.

    The level part gives each term's mean. With the base gap they sum to the mean
    disagreement. The shape part gives each term's share of the variance of d
    across listings, cov(d_f, d) / var(d). The shares sum to one and can be
    negative. Features are ranked by their mean absolute contribution difference.
    The top ones are itemised and the rest pooled, so both scopes add up.
    """
    base_gap, by_family = disagreement_parts(source, target, families)
    ranking = (source.contributions - target.contributions).abs().mean()
    top = list(ranking.sort_values(ascending=False).index[:TOP_FEATURES])
    groups = pd.Series(
        np.where(families.index.isin(top), families.index, OTHER_FEATURES),
        index=families.index,
    )
    _, by_feature = disagreement_parts(source, target, groups)
    by_feature = by_feature[[*top, OTHER_FEATURES]]
    disagreement = base_gap + by_family.sum(axis=1).to_numpy()
    draws = bootstrap_statistics(
        sample,
        {
            "family": partial(
                weighted_means, values=np.column_stack([by_family, disagreement])
            ),
            "family_share": partial(
                variance_shares, parts=by_family.to_numpy(), total=disagreement
            ),
            "feature": partial(weighted_means, values=by_feature.to_numpy()),
            "feature_share": partial(
                variance_shares, parts=by_feature.to_numpy(), total=disagreement
            ),
        },
    )
    records: list[dict[str, object]] = [
        {
            "scope": "model",
            "component": "base",
            **interval_fields(np.full(len(draws["family"]), base_gap), "level_"),
        },
        {
            "scope": "model",
            "component": "total",
            **interval_fields(draws["family"][:, -1], "level_"),
        },
    ]
    for scope, parts in (("family", by_family), ("feature", by_feature)):
        for number, component in enumerate(parts.columns):
            records.append(
                {
                    "scope": scope,
                    "component": component,
                    "mean_absolute_difference": float(parts[component].abs().mean()),
                    **interval_fields(draws[scope][:, number], "level_"),
                    **interval_fields(
                        draws[f"{scope}_share"][:, number], "share_", percentages=False
                    ),
                }
            )
    return pd.DataFrame(records)


def reported_values(predictors: pd.DataFrame, feature: str) -> pd.Series:
    """Return a feature on its reported scale, with log1p counts back as counts."""
    values = predictors[feature]
    if feature in LOG1P_FEATURES:
        return pd.Series(np.rint(np.expm1(values.to_numpy())), index=values.index)
    return values


def shap_sample(
    data: PreparedData,
    attributions: dict[tuple[str, str], Attribution],
    families: pd.Series,
) -> pd.DataFrame:
    """Sample each city's own family contributions and figure colour variables."""
    colour_features = (
        "accommodates",
        "bedrooms",
        "amenity_count",
        "reviews_per_month",
        "nearby_listings",
        "minimum_stay",
        "availability_365",
        "host_is_superhost",
    )
    rng = np.random.default_rng(SHAP_SAMPLE_SEED)
    amenities = families.index[families.eq("amenity")]
    samples = []
    for city, positions in city_rows(data).items():
        selected = rng.choice(positions, size=SHAP_SAMPLE_SIZE, replace=False)
        keys = data.listings.iloc[selected][KEYS]
        frame = data.predictors.iloc[selected]
        contributions = group_sums(
            attributions[(city, city)].contributions.loc[frame.index], families
        ).astype(np.float32)
        contributions.columns = [
            f"contribution_{str(family).replace(' ', '_')}" for family in contributions
        ]
        colours = pd.DataFrame(
            {
                feature: (
                    frame[amenities].sum(axis=1)
                    if feature == "amenity_count"
                    else reported_values(frame, feature)
                )
                for feature in colour_features
            }
        )
        samples.append(pd.concat([keys, contributions, colours], axis="columns"))
    return pd.concat(samples, ignore_index=True)


def shared_bins(values: pd.Series) -> tuple[str, pd.Series, pd.Series]:
    """Bin a feature pooled over both cities and return the binning and bounds.

    Whole-number features with few distinct values keep each value. The others
    use deciles of the pooled distribution: tied deciles merge, and each bin is
    (lower, upper] except the first, which also holds its lower bound. Missing
    values keep missing bounds and so form their own bin.
    """
    observed = values.dropna()
    if observed.eq(observed.round()).all() and observed.nunique() <= VALUE_LEVELS:
        return "value", values, values
    edges = np.unique(np.quantile(observed, np.linspace(0, 1, DEPENDENCE_BINS + 1)))
    upper = np.clip(np.searchsorted(edges, values, side="left"), 1, len(edges) - 1)
    present = values.notna()
    return (
        "decile",
        pd.Series(edges[upper - 1], index=values.index).where(present),
        pd.Series(edges[upper], index=values.index).where(present),
    )


def dependence(
    data: PreparedData, attributions: dict[tuple[str, str], Attribution]
) -> pd.DataFrame:
    """Summarise each dependence feature's contributions within shared bins."""
    rows = city_rows(data)
    names = [f"p{round(100 * quantile)}" for quantile in DEPENDENCE_QUANTILES]
    tables = []
    for feature in DEPENDENCE_FEATURES:
        binning, lower, upper = shared_bins(reported_values(data.predictors, feature))
        for (model_city, evaluation_city), attribution in attributions.items():
            positions = rows[evaluation_city]
            grouped = pd.DataFrame(
                {
                    "lower": lower.iloc[positions],
                    "upper": upper.iloc[positions],
                    "contribution": attribution.contributions[feature],
                }
            ).groupby(["lower", "upper"], dropna=False)["contribution"]
            summary = grouped.quantile(np.array(DEPENDENCE_QUANTILES)).unstack()
            summary.columns = names
            tables.append(
                summary.assign(listings=grouped.size())
                .reset_index()
                .assign(
                    feature=feature,
                    binning=binning,
                    model_city=model_city,
                    evaluation_city=evaluation_city,
                )
            )
    table = pd.concat(tables, ignore_index=True)
    table["missing"] = table["lower"].isna()
    for name in names:
        table[f"{name}_pct"] = np.expm1(table[name])
    return table[
        [
            "feature",
            "binning",
            "lower",
            "upper",
            "missing",
            "model_city",
            "evaluation_city",
            "listings",
            *names,
            *(f"{name}_pct" for name in names),
        ]
    ]


def permute_columns(
    frame: pd.DataFrame, columns: list[str], order: NDArray[np.intp]
) -> pd.DataFrame:
    """Move a family's columns together by one row permutation; keep the others."""
    permuted = frame.copy()
    permuted[columns] = frame[columns].iloc[order].set_axis(frame.index)
    return permuted


def pooled_errors(
    models: list[LGBMRegressor], frames: list[pd.DataFrame], response: Floats
) -> Floats:
    """Predict each test fold with its own model and pool MdAPE and log MAE."""
    residual = (
        np.concatenate(
            [
                np.asarray(model.predict(frame), dtype=np.float64)
                for model, frame in zip(models, frames, strict=True)
            ]
        )
        - response
    )
    return np.array([np.median(np.abs(np.expm1(residual))), np.mean(np.abs(residual))])


def permutation_importance(data: PreparedData, families: pd.Series) -> pd.DataFrame:
    """Measure each family's grouped permutation importance on unseen neighbourhoods.

    LightGBM is refitted on the rung-3 folds of one seed. In each test fold the
    columns of a family move together under one shared row permutation. That keeps
    the relations within the family and breaks those with the price and with the
    other families. Increases are in pooled out-of-fold MdAPE and mean absolute
    log error, relative to the unpermuted predictions.
    """
    started = perf_counter()
    rng = np.random.default_rng(SHUFFLE_SEED)
    target = data.listings["log_price"].to_numpy(dtype=np.float64)
    members = {
        str(family): list(features.index)
        for family, features in families.groupby(families, sort=False)
    }
    records = []
    for city in city_rows(data):
        splits = list(
            test_splits(
                data.listings, city, PERMUTATION_RUNG, PERMUTATION_MODEL_SEED, FOLDS
            )
        )
        models = [
            LGBMRegressor(
                **LGBM_PARAMETERS,
                random_state=PERMUTATION_MODEL_SEED,
                n_jobs=LIGHTGBM_THREADS,
            ).fit(data.predictors.iloc[train], target[train])
            for train, _ in splits
        ]
        tests = [data.predictors.iloc[test] for _, test in splits]
        response = np.concatenate([target[test] for _, test in splits])
        base = pooled_errors(models, tests, response)
        for family, columns in members.items():
            increases = np.array(
                [
                    pooled_errors(
                        models,
                        [
                            permute_columns(frame, columns, rng.permutation(len(frame)))
                            for frame in tests
                        ],
                        response,
                    )
                    - base
                    for _ in range(PERMUTATION_REPEATS)
                ]
            )
            summary = {
                "mean": increases.mean(axis=0),
                "min": increases.min(axis=0),
                "max": increases.max(axis=0),
            }
            records.append(
                {
                    "city": city,
                    "family": family,
                    "features": len(columns),
                    "repeats": PERMUTATION_REPEATS,
                    "base_mdape": float(base[0]),
                    "base_mae_log": float(base[1]),
                    **{
                        f"{metric}_increase_{statistic}": float(values[number])
                        for number, metric in enumerate(("mdape", "mae_log"))
                        for statistic, values in summary.items()
                    },
                }
            )
        print(
            f"{city}: permutation importance {perf_counter() - started:.2f} s",
            flush=True,
        )
    return pd.DataFrame(records)


def accumulated_local_effects(
    predict: Callable[[pd.DataFrame], Floats], frame: pd.DataFrame, feature: str
) -> pd.DataFrame:
    """Compute the first-order ALE curve of a discrete numeric feature.

    Follows Apley and Zhu (2020), Journal of the Royal Statistical Society B
    82(4), pp. 1059 to 1086, on the grid of the feature's distinct observed values
    z_0 < ... < z_K. A listing in the interval (z_(k-1), z_k] contributes the
    change in prediction when its value moves from z_(k-1) to z_k with its other
    features held fixed. The first interval also holds z_0. The mean changes
    accumulate along the grid, and the curve is centred on its mean over the
    listings. Listings with the feature missing are left out.
    """
    observed = frame.loc[frame[feature].notna()]
    values = observed[feature].to_numpy(dtype=np.float64)
    grid, listings = np.unique(values, return_counts=True)
    position = np.searchsorted(grid, values)
    end = np.maximum(position, 1)
    changes = predict(observed.assign(**{feature: grid[end]})) - predict(
        observed.assign(**{feature: grid[end - 1]})
    )
    local = (
        np.bincount(end, weights=changes, minlength=len(grid))[1:]
        / np.bincount(end, minlength=len(grid))[1:]
    )
    accumulated = np.concatenate([[0.0], np.cumsum(local)])
    return pd.DataFrame(
        {
            "value": grid,
            "listings": listings,
            "ale": accumulated - accumulated[position].mean(),
        }
    )


def ale_tables(
    data: PreparedData,
    boosters: dict[str, list[Booster]],
    attributions: dict[tuple[str, str], Attribution],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ALE curves of each city's model on its own listings and compare.

    The comparison gives, between a feature's 10th and 90th percentile values,
    the change in ALE and the change in the median TreeSHAP contribution of
    listings at those values. ALE only moves each listing across the interval
    it occupies, so correlated features stay near their observed combinations.
    """
    curves, comparisons = [], []
    for city, positions in city_rows(data).items():
        frame = data.predictors.iloc[positions]
        contributions = attributions[(city, city)].contributions
        for feature in ALE_FEATURES:
            curve = accumulated_local_effects(
                partial(predict_mean, boosters[city]), frame, feature
            )
            curves.append(curve.assign(city=city, feature=feature))
            low, high = np.quantile(
                frame[feature].dropna(), ALE_RANGE, method="inverted_cdf"
            )
            ale = curve.set_index("value")["ale"]
            median = contributions[feature].groupby(frame[feature]).median()
            comparisons.append(
                {
                    "city": city,
                    "feature": feature,
                    "low_quantile": ALE_RANGE[0],
                    "high_quantile": ALE_RANGE[1],
                    "low_value": float(low),
                    "high_value": float(high),
                    "ale_change": float(ale[high] - ale[low]),
                    "shap_median_change": float(median[high] - median[low]),
                }
            )
    curve_table = pd.concat(curves, ignore_index=True)
    curve_table["ale_pct"] = np.expm1(curve_table["ale"])
    comparison = pd.DataFrame(comparisons)
    for column in ("ale_change", "shap_median_change"):
        comparison[f"{column}_pct"] = np.expm1(comparison[column])
    columns = ["city", "feature", "value", "listings", "ale", "ale_pct"]
    return curve_table[columns], comparison


def interpret() -> None:
    """Fit the final city models, attribute their predictions and write summaries."""
    data = prepare_fit_data()
    cache = interpret_cache()
    print(f"Interpretation cache: {cache}", flush=True)
    boosters = final_models(data, cache)
    attributions = city_attributions(data, boosters, cache)
    # Families and readable names come from the committed feature audit table.
    table = data.feature_table.set_index("feature").loc[data.predictors.columns]
    families = table["family"]
    labels = table["amenity_family"].fillna(pd.Series(table.index, index=table.index))
    binary = list(table.index[table["type"].eq("binary")])

    # Every interval for one evaluation city uses the same crossed resamples.
    rows = city_rows(data)
    importances, premium_tables, transfers = [], [], []
    identity = {}
    for city, positions in rows.items():
        started = perf_counter()
        sample = data.listings.iloc[positions]
        frame = data.predictors.iloc[positions]
        for model_city in rows:
            importances.append(
                importance(sample, attributions[(model_city, city)], families).assign(
                    model_city=model_city, evaluation_city=city
                )
            )
        own = attributions[(city, city)]
        premium_tables.append(premiums(sample, frame, own, binary).assign(city=city))
        # The parts must add up to the models' own predictions on every listing.
        (source_city,) = [other for other in rows if other != city]
        source = attributions[(source_city, city)]
        base_gap, parts = disagreement_parts(source, own, families)
        disagreement = predict_mean(boosters[source_city], frame) - predict_mean(
            boosters[city], frame
        )
        gap = float(np.abs(base_gap + parts.sum(axis=1) - disagreement).max())
        identity[f"{source_city} to {city}"] = gap
        print(
            f"Transfer identity {source_city} to {city}: max |difference| {gap:.2e}",
            flush=True,
        )
        transfers.append(
            transfer_attribution(sample, source, own, families).assign(
                source_city=source_city, target_city=city
            )
        )
        elapsed = perf_counter() - started
        print(f"{city}: bootstrap summaries {elapsed:.2f} s", flush=True)

    importance_table = pd.concat(importances, ignore_index=True)
    # Retain the published labels on per-feature rows. The feature audit and
    # the family rows describe the current grouping.
    feature_families = families.copy()
    feature_families.loc["minimum_stay"] = "structure"
    feature_families.loc[["availability_30", "availability_365"]] = "availability"
    importance_table["family"] = (
        importance_table["name"].map(feature_families).fillna(importance_table["name"])
    )
    # Label features by amenity family where they have one.
    importance_table["label"] = (
        importance_table["name"].map(labels).fillna(importance_table["name"])
    )
    premium_table = pd.concat(premium_tables, ignore_index=True)
    premium_table["label"] = premium_table["level"].fillna(
        premium_table["feature"].map(labels)
    )
    transfer_table = pd.concat(transfers, ignore_index=True)
    transfer_table["label"] = (
        transfer_table["component"].map(labels).fillna(transfer_table["component"])
    )
    curves, comparison = ale_tables(data, boosters, attributions)
    outputs = {
        "shap_importance": importance_table[
            [
                "model_city",
                "evaluation_city",
                "scope",
                "family",
                "name",
                "label",
                *limit_columns(),
            ]
        ],
        "shap_dependence": dependence(data, attributions),
        "attributed_premiums": premium_table[
            [
                "city",
                "kind",
                "feature",
                "level",
                "label",
                "listings",
                "prevalence",
                *limit_columns(),
                "undefined_replicates",
            ]
        ],
        "transfer_attribution": transfer_table[
            [
                "source_city",
                "target_city",
                "scope",
                "component",
                "label",
                "mean_absolute_difference",
                *limit_columns("level_"),
                *limit_columns("share_", percentages=False),
            ]
        ],
        "permutation_importance": permutation_importance(data, families),
        "ale": curves,
        "ale_comparison": comparison,
    }
    for name, output in outputs.items():
        output.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    figure_sample = shap_sample(data, attributions, families)
    figure_sample.to_parquet(
        RESULTS_DIR / "shap_sample.parquet", compression="zstd", index=False
    )

    path = RESULTS_DIR / "analysis_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["interpret"] = {
        "final_models": "lgbm on all of each city per seed, as rung 4's training",
        "contributions": "LightGBM TreeSHAP, tree path dependent, averaged over seeds",
        "contribution_storage": "float32 in the ignored cache",
        "additivity_tolerance": ADDITIVITY_TOLERANCE,
        "intervals": "crossed bootstrap of the evaluation city, models fixed",
        "shap_sample": {
            "size_per_city": SHAP_SAMPLE_SIZE,
            "seed": SHAP_SAMPLE_SEED,
            "scope": "own-city models on their own listings",
            "columns": list(figure_sample.columns),
        },
        "dependence": {
            "features": DEPENDENCE_FEATURES,
            "value_levels": VALUE_LEVELS,
            "bins": DEPENDENCE_BINS,
            "quantiles": DEPENDENCE_QUANTILES,
            "reported_as_counts": LOG1P_FEATURES,
        },
        "transfer": {
            "top_features": TOP_FEATURES,
            "ranking": "mean absolute contribution difference on target listings",
            "identity_max_abs": identity,
        },
        "permutation": {
            "rung": PERMUTATION_RUNG,
            "model_seed": PERMUTATION_MODEL_SEED,
            "repeats": PERMUTATION_REPEATS,
            "shuffle_seed": SHUFFLE_SEED,
        },
        "ale": {
            "features": ALE_FEATURES,
            "grid": "distinct observed values",
            "comparison_quantiles": ALE_RANGE,
        },
    }
    write_manifest(path, manifest)
