"""Summarise the validation ladder and the direction-specific city transfers."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from analysis.bootstrap import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    CONFIDENCE_LEVEL,
    METRICS,
    ErrorMetrics,
    Floats,
    MedianOrder,
    RankOrder,
    ResponseBootstrap,
    Weights,
    bootstrap_weights,
    interval,
    transfer_level_shape,
)
from analysis.fit import FitPlan, models_on_rung, prediction_cache, prediction_path
from analysis.study import KEYS, PROCESSED_DIR, RESULTS_DIR, write_manifest

# The contrast order is reported explicitly. The rungs are crossed alternatives.
# The city step applies only to the models fitted on rung 4.
LADDER_CONTRASTS = ((2, 1), (3, 2), (3, 1), (4, 3))
# Each pair is the first model minus the second on every rung both were fitted.
MODEL_CONTRASTS = (("lgbm", "ridge"), ("lgbm_coords", "lgbm"))
# LightGBM's gap over ridge is compared between rungs: each rung against random
# listings, and the last step from a new neighbourhood to a new city.
GAP_MODELS = ("lgbm", "ridge")
GAP_CONTRASTS = ((2, 1), (3, 1), (4, 1), (4, 3))
type Case = tuple[str, int]


@dataclass(frozen=True)
class EvaluatedCase:
    """Seed-averaged listing errors, joint bootstrap draws and per-seed metrics."""

    errors: ErrorMetrics
    metrics: Floats
    by_seed: Floats
    level: Floats | None
    shifted_mdape: Floats | None


def read_predictions(
    sample: pd.DataFrame, city: str, plan: FitPlan, cache: Path
) -> dict[Case, Floats]:
    """Align each prediction and seed to the same evaluation city listing keys."""
    keys = pd.MultiIndex.from_frame(sample[KEYS])
    outcomes = {}
    for rung in plan.rungs:
        for model in models_on_rung(plan, rung):
            predictions = []
            for seed in plan.seeds:
                path = prediction_path(cache, plan, city, rung, seed, model)
                table = pd.read_parquet(path)
                series = table.set_index(KEYS)["prediction"]
                if not series.index.is_unique or len(series) != len(keys):
                    raise ValueError(
                        f"Incomplete or duplicate held-out predictions: {path}"
                    )
                aligned = series.reindex(keys).to_numpy(dtype=np.float64)
                if not np.isfinite(aligned).all():
                    raise ValueError(
                        f"Missing or non-finite held-out predictions: {path}"
                    )
                predictions.append(aligned)
            outcomes[(model, rung)] = np.column_stack(predictions)
    return outcomes


def _seed_metrics(
    response: Floats, predictions: Floats, sample: ResponseBootstrap
) -> Floats:
    """Calculate each seed's unweighted metric before taking its range."""
    return np.vstack(
        [
            ErrorMetrics.from_predictions(response, values[:, None]).evaluate(sample)
            for values in predictions.T
        ]
    )


def replicate_weights(sample: pd.DataFrame) -> Iterator[Weights]:
    """Yield unit weights, then the seeded crossed host and neighbourhood resamples.

    Every table computed on one evaluation city uses these same resamples, and
    the first row reproduces the original sample, as `interval` expects.
    """
    hosts, _ = pd.factorize(sample["host_id"], sort=True)
    neighbourhoods, _ = pd.factorize(sample["neighbourhood_cleansed"], sort=True)
    yield np.ones((1, len(sample)), dtype=np.int64)
    yield from bootstrap_weights(
        hosts, neighbourhoods, np.random.default_rng(BOOTSTRAP_SEED)
    )


def evaluate_city(
    sample: pd.DataFrame, predictions: dict[Case, Floats], *, report_transfer: bool
) -> dict[Case, EvaluatedCase]:
    """Evaluate all cases in a city using the same 2,000 crossed resamples."""
    started = perf_counter()
    response = sample["log_price"].to_numpy(dtype=np.float64)
    order = RankOrder.from_values(response)
    unit = np.ones((1, len(sample)), dtype=np.int64)
    unit_sample = ResponseBootstrap.prepare(unit, response, order)
    by_case = {
        case: ErrorMetrics.from_predictions(response, values)
        for case, values in predictions.items()
    }
    seed_metrics = {
        case: _seed_metrics(response, values, unit_sample)
        for case, values in predictions.items()
    }
    level_orders = {
        case: MedianOrder.from_values(errors.signed)
        for case, errors in by_case.items()
        if report_transfer and case[1] in (3, 4) and (case[0], 4) in by_case
    }
    transfer_ratios = {
        case: np.exp(values - response[:, None])
        for case, values in predictions.items()
        if report_transfer and case[1] == 4
    }

    stats: dict[Case, list[Floats]] = {case: [] for case in by_case}
    levels: dict[Case, list[Floats]] = {case: [] for case in level_orders}
    shifted: dict[Case, list[Floats]] = {case: [] for case in transfer_ratios}
    for block, weights in enumerate(replicate_weights(sample)):
        batch_started = perf_counter()
        weighted = ResponseBootstrap.prepare(weights, response, order)
        for case, errors in by_case.items():
            stats[case].append(errors.evaluate(weighted))
        for case, median_order in level_orders.items():
            if case in transfer_ratios:
                level, shift_mdape = transfer_level_shape(
                    transfer_ratios[case], median_order, weights
                )
                shifted[case].append(shift_mdape)
            else:
                level = median_order.median(weights)
            levels[case].append(level)
        if block == 1:
            projected = (
                (perf_counter() - batch_started) * BOOTSTRAP_REPLICATES / len(weights)
            )
            print(
                f"{sample['city'].iloc[0]}: projected bootstrap {projected:.2f} s "
                f"({len(by_case)} cases)",
                flush=True,
            )

    print(
        f"{sample['city'].iloc[0]}: actual evaluation {perf_counter() - started:.2f} s",
        flush=True,
    )
    return {
        case: EvaluatedCase(
            errors,
            np.concatenate(stats[case]),
            seed_metrics[case],
            np.concatenate(levels[case]) if case in levels else None,
            np.concatenate(shifted[case]) if case in shifted else None,
        )
        for case, errors in by_case.items()
    }


def _interval_fields(values: Floats, prefix: str = "") -> dict[str, float]:
    return dict(
        zip(
            (f"{prefix}{key}" for key in ("estimate", "lower", "upper")),
            interval(values),
            strict=True,
        )
    )


def metric_table(city: str, summaries: dict[Case, EvaluatedCase]) -> pd.DataFrame:
    """Format each model and rung with its confidence interval and seed range."""
    return pd.DataFrame(
        [
            {
                "city": city,
                "model": model,
                "rung": rung,
                "metric": metric,
                **_interval_fields(summary.metrics[:, number]),
                "seed_min": float(summary.by_seed[:, number].min()),
                "seed_max": float(summary.by_seed[:, number].max()),
            }
            for (model, rung), summary in summaries.items()
            for number, metric in enumerate(METRICS)
        ]
    )


def _differences(city: str, summaries: dict[Case, EvaluatedCase]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "city": city,
                "model": model,
                "higher_rung": higher,
                "lower_rung": lower,
                "metric": metric,
                **_interval_fields(
                    summaries[(model, higher)].metrics[:, number]
                    - summaries[(model, lower)].metrics[:, number]
                ),
            }
            for model in sorted({model for model, _ in summaries})
            for higher, lower in LADDER_CONTRASTS
            if (model, higher) in summaries
            for number, metric in enumerate(METRICS)
        ]
    )


def _model_differences(city: str, summaries: dict[Case, EvaluatedCase]) -> pd.DataFrame:
    """Contrast two models on the same rung, listings and resamples."""
    return pd.DataFrame(
        [
            {
                "city": city,
                "model": model,
                "baseline_model": baseline,
                "rung": rung,
                "metric": metric,
                **_interval_fields(
                    summaries[(model, rung)].metrics[:, number]
                    - summaries[(baseline, rung)].metrics[:, number]
                ),
            }
            for model, baseline in MODEL_CONTRASTS
            for rung in sorted({rung for _, rung in summaries})
            if (model, rung) in summaries and (baseline, rung) in summaries
            for number, metric in enumerate(METRICS)
        ]
    )


def _transfer(
    target: str, source: str, summaries: dict[Case, EvaluatedCase]
) -> pd.DataFrame:
    """Contrast transfer with local rung 3 using matched target-city replicates."""
    records = []
    ranks = METRICS.index("spearman")
    absolute_percentage = METRICS.index("mdape")
    for (model, rung), transfer in summaries.items():
        if rung != 4:
            continue
        local = summaries[(model, 3)]
        assert transfer.level is not None and transfer.shifted_mdape is not None
        assert local.level is not None
        metrics = {
            "level_log": (transfer.level, local.level),
            "level_percentage": (np.expm1(transfer.level), np.expm1(local.level)),
            "mdape_after_shift": (
                transfer.shifted_mdape,
                local.metrics[:, absolute_percentage],
            ),
            "spearman": (transfer.metrics[:, ranks], local.metrics[:, ranks]),
        }
        for metric, (transferred, own) in metrics.items():
            records.append(
                {
                    "source_city": source,
                    "target_city": target,
                    "model": model,
                    "metric": metric,
                    **_interval_fields(transferred),
                    **_interval_fields(own, "target_rung3_"),
                    **_interval_fields(transferred - own, "difference_"),
                }
            )
    return pd.DataFrame(records)


def _gap_changes(city: str, summaries: dict[Case, EvaluatedCase]) -> pd.DataFrame:
    """Compare the model gap between two rungs, pairing all four cases per resample.

    The gap is the first model's metric minus the second's on the same rung.
    """
    model, baseline = GAP_MODELS
    gaps = {
        rung: summaries[(model, rung)].metrics - summaries[(baseline, rung)].metrics
        for rung in {rung for contrast in GAP_CONTRASTS for rung in contrast}
    }
    return pd.DataFrame(
        [
            {
                "city": city,
                "model": model,
                "baseline_model": baseline,
                "higher_rung": higher,
                "lower_rung": lower,
                "metric": metric,
                **_interval_fields(gaps[higher][:, number] - gaps[lower][:, number]),
            }
            for higher, lower in GAP_CONTRASTS
            for number, metric in enumerate(METRICS)
        ]
    )


def _individual(
    sample: pd.DataFrame,
    model: str,
    rung: int,
    seeds: tuple[int, ...],
    predictions: Floats,
) -> pd.DataFrame:
    """Keep each seed's held-out prediction, from which every listing error follows."""
    return sample[[*KEYS, "log_price"]].assign(
        model=model,
        rung=rung,
        **{
            f"prediction_seed_{seed}": values
            for seed, values in zip(seeds, predictions.T, strict=True)
        },
    )


def summarise() -> None:
    """Write listing predictions, intervals, paired contrasts and seed-level metrics."""
    listings = pd.read_parquet(PROCESSED_DIR / "listings.parquet")
    listings["log_price"] = np.log(listings["price_brl"].astype("float64"))
    cities = sorted(str(city) for city in listings["city"].unique())
    cache = prediction_cache()
    plan = FitPlan()
    ladder, differences, model_differences, transfer = [], [], [], []
    gap_changes = []
    listing_predictions = []
    spread = []
    for city in cities:
        sample = listings.loc[listings["city"].eq(city)]
        predictions = read_predictions(sample, city, plan, cache)
        summaries = evaluate_city(sample, predictions, report_transfer=True)
        (source,) = [other for other in cities if other != city]
        ladder.append(metric_table(city, summaries))
        differences.append(_differences(city, summaries))
        model_differences.append(_model_differences(city, summaries))
        gap_changes.append(_gap_changes(city, summaries))
        transfer.append(_transfer(city, source, summaries))
        for (model, rung), case in summaries.items():
            listing_predictions.append(
                _individual(sample, model, rung, plan.seeds, predictions[(model, rung)])
            )
            for number, metric in enumerate(METRICS):
                values = case.by_seed[:, number]
                for seed, value in zip(plan.seeds, values, strict=True):
                    spread.append(
                        {
                            "city": city,
                            "model": model,
                            "rung": rung,
                            "metric": metric,
                            "seed": seed,
                            "estimate": value,
                            "seed_min": values.min(),
                            "seed_max": values.max(),
                        }
                    )

    for name, frames in (
        ("ladder", ladder),
        ("ladder_differences", differences),
        ("model_differences", model_differences),
        ("model_gap_changes", gap_changes),
        ("transfer", transfer),
    ):
        pd.concat(frames, ignore_index=True).to_csv(
            RESULTS_DIR / f"{name}.csv", index=False
        )
    pd.DataFrame(spread).to_csv(RESULTS_DIR / "seed_spread.csv", index=False)
    held_out = pd.concat(listing_predictions, ignore_index=True)
    labels = [*KEYS, "model", "rung"]
    floats = [column for column in held_out if column not in labels]
    # Sorting by listing turns the repeated keys and outcomes into runs. The byte
    # stream split gives zstd each byte position of the predictions separately.
    held_out.astype(
        dict.fromkeys(floats, "float32")
        | dict.fromkeys(["city", "model", "rung"], "category")
    ).sort_values(labels, ignore_index=True).to_parquet(
        RESULTS_DIR / "listing_predictions.parquet",
        index=False,
        compression="zstd",
        compression_level=19,
        use_dictionary=[*labels, "log_price"],
        use_byte_stream_split=[column for column in floats if column != "log_price"],
    )
    path = RESULTS_DIR / "analysis_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["bootstrap"] = {
        "method": "Owen pigeonhole bootstrap, fixed predictions",
        "factors": ["host_id", "neighbourhood_cleansed"],
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "confidence_level": CONFIDENCE_LEVEL,
        "median": "midpoint of the two middle integer-weighted positions",
        "spearman": "weighted Pearson correlation of weighted mid-ranks",
    }
    manifest["transfer"] = {
        "level": "median seed-averaged signed log error",
        "shape_mdape": "average per-listing errors after shifting each seed prediction",
        "comparison": "local rung 3, unshifted mdape",
    }
    write_manifest(path, manifest)
