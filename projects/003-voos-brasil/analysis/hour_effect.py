"""Tabulate departure delays and quantify uncertainty by scheduled time of day."""

from typing import Final

import airportsdata
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from statsmodels.stats.proportion import proportion_confint  # type: ignore[import-untyped]

from analysis.adjustment import PARAMETER_DRAWS, fit_adjusted_shares
from pipeline.departures import MINUTES_PER_DAY

# CGNA and industry rankings use the common 15-minute departure threshold.
LATE_THRESHOLD_MINUTES = 15
# Split scheduled hours into thirds for the more granular delay profile.
BIN_WIDTH_MINUTES = 20
# Draw enough day samples to estimate both tails of the percentile intervals.
BOOTSTRAP_REPLICATES = 2_000
# Use the same pointwise coverage for bootstrap, Wilson and adjusted intervals.
CONFIDENCE_LEVEL = 0.95
# Fix the seed so the bootstrap and coefficient simulations are reproducible.
RANDOM_SEED = 2025
# Track upper-tail delays and check whether the hourly pattern persists for
# longer delays than the main punctuality threshold.
UPPER_DELAY_QUANTILE = 0.9
# Use the same empirical CDF definition with and without bootstrap weights.
QUANTILE_METHOD: Final = "inverted_cdf"
# ANAC publishes delay percentages at the 30- and 60-minute thresholds.
ROBUSTNESS_THRESHOLDS = (LATE_THRESHOLD_MINUTES, 30, 60)
# Source timestamps use Brasília time for all airports.
SOURCE_TIME_ZONE = "America/Sao_Paulo"

HOURS = pd.RangeIndex(MINUTES_PER_DAY // 60, name="hour")
BIN_STARTS = pd.RangeIndex(0, MINUTES_PER_DAY, BIN_WIDTH_MINUTES, name="bin_start")
TAIL = (1 - CONFIDENCE_LEVEL) / 2


def day_bootstrap_weights(
    day_count: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Draw whole-day multiplicities, sampling as many days as were observed.

    Each matrix row gives one replicate's multiplicity for every calendar day.
    Use floats for matrix products with flight counts, which remain exact at
    the counts used here.
    """
    probabilities = np.full(day_count, 1 / day_count)
    return rng.multinomial(day_count, probabilities, size=BOOTSTRAP_REPLICATES).astype(
        np.float64
    )


def summarise_shares(
    flights: pd.DataFrame, by: list[str], index: pd.Index | None = None
) -> pd.DataFrame:
    """Return counts and shares, with zero counts for requested empty groups."""
    counts = flights.groupby(by).agg(
        departures=("late", "size"), late_departures=("late", "sum")
    )
    if index is not None:
        counts = counts.reindex(index, fill_value=0)
    return counts.assign(share_late=counts["late_departures"] / counts["departures"])


def share_late_by_hour(
    flights: pd.DataFrame, weights: NDArray[np.float64]
) -> pd.DataFrame:
    """Estimate each hourly share with day-bootstrap and Wilson intervals.

    Parameters
    ----------
    flights
        One row per departure, with hour, binary lateness and integer day
        codes aligned to the columns of weights.
    weights
        Bootstrap day multiplicities, with replicates in rows.
    """
    shares = summarise_shares(flights, ["hour"], HOURS)
    daily = summarise_shares(flights, ["day_code", "hour"])
    boot_counts = {}
    for column in ("departures", "late_departures"):
        daily_counts = (
            daily[column]
            .unstack("hour", fill_value=0)
            .reindex(index=range(weights.shape[1]), columns=HOURS, fill_value=0)
        )
        boot_counts[column] = weights @ daily_counts.to_numpy(dtype=np.float64)
    # A sampled set of days can contain no flights at a very sparse hour.
    # Use only replicates with a defined share for that hour.
    denominator = boot_counts["departures"]
    boot_shares = np.divide(
        boot_counts["late_departures"],
        denominator,
        out=np.full_like(denominator, np.nan),
        where=denominator > 0,
    )
    observed = shares["departures"].gt(0)
    boot_lower, boot_upper = np.nanquantile(
        boot_shares[:, observed], [TAIL, 1 - TAIL], axis=0
    )
    wilson_lower, wilson_upper = proportion_confint(
        shares.loc[observed, "late_departures"].to_numpy(),
        shares.loc[observed, "departures"].to_numpy(),
        alpha=1 - CONFIDENCE_LEVEL,
        method="wilson",
    )
    shares.loc[observed, "bootstrap_lower"] = boot_lower
    shares.loc[observed, "bootstrap_upper"] = boot_upper
    shares.loc[observed, "wilson_lower"] = wilson_lower
    shares.loc[observed, "wilson_upper"] = wilson_upper
    return shares.reset_index()


def delay_quantiles_by_bin(
    flights: pd.DataFrame, weights: NDArray[np.float64]
) -> pd.DataFrame:
    """Estimate median and p90 delays, with a day-bootstrap interval for p90.

    For the median and p90, use the smallest observed delay at which the
    empirical CDF reaches the requested probability (NumPy's inverted CDF).
    Bootstrap replicates use the same definition, weighting each delay by its
    count across the sampled days.
    """
    estimates = []
    for bin_start, sample in flights.groupby("bin_start"):
        delays = sample["delay_minutes"].to_numpy(dtype=np.float64)
        median, p90 = np.quantile(
            delays, [0.5, UPPER_DELAY_QUANTILE], method=QUANTILE_METHOD
        )
        daily_counts = (
            sample.groupby(["day_code", "delay_minutes"])
            .size()
            .unstack(fill_value=0)
            .reindex(range(weights.shape[1]), fill_value=0)
        )
        replicate_counts = weights @ daily_counts.to_numpy(dtype=np.float64)
        # A sampled set of days may contain no flights in a sparse bin.
        replicate_counts = replicate_counts[replicate_counts.any(axis=1)]
        if len(replicate_counts):
            values = daily_counts.columns.to_numpy(dtype=np.float64)
            boot_p90 = np.quantile(
                np.broadcast_to(values, replicate_counts.shape),
                UPPER_DELAY_QUANTILE,
                axis=1,
                weights=replicate_counts,
                method=QUANTILE_METHOD,
            )
            lower, upper = np.quantile(boot_p90, [TAIL, 1 - TAIL])
        else:
            lower, upper = np.nan, np.nan
        estimates.append((bin_start, len(sample), median, p90, lower, upper))

    quantiles = (
        pd.DataFrame(
            estimates,
            columns=[
                "bin_start",
                "departures",
                "median_delay_minutes",
                "p90_delay_minutes",
                "p90_bootstrap_lower",
                "p90_bootstrap_upper",
            ],
        )
        .set_index("bin_start")
        .reindex(BIN_STARTS)
    )
    quantiles["departures"] = quantiles["departures"].fillna(0).astype(int)
    return quantiles.reset_index()


def robustness_shares(
    flights: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compare thresholds, date-error treatments and matched time bases.

    The two time bases share the departures with known origin time zones.
    Other variants use the whole population before any date-error exclusion.
    """
    corrected = flights["date_corrected"]
    airports = airportsdata.load("ICAO")
    zone_by_origin = {
        code: airport["tz"] for code, airport in airports.items() if airport["tz"]
    }
    time_zones = flights["origin"].map(zone_by_origin)
    unknown = flights.loc[time_zones.isna(), "origin"].value_counts()
    unknown_origins = {str(code): int(count) for code, count in unknown.items()}
    local_hours = []
    for zone, scheduled in flights["scheduled_departure"].groupby(time_zones):
        local_hours.append(
            scheduled.dt.tz_localize(SOURCE_TIME_ZONE).dt.tz_convert(zone).dt.hour
        )
    local_hour = pd.concat(local_hours)
    known_time_zone = flights.loc[local_hour.index]

    variants = [
        (flights, threshold, "as_built", "brasilia", "all")
        for threshold in ROBUSTNESS_THRESHOLDS
    ]
    variants += [
        (
            flights.loc[~corrected],
            LATE_THRESHOLD_MINUTES,
            "exclude_corrected",
            "brasilia",
            "all",
        ),
        (
            flights.assign(delay_minutes=flights["recorded_delay_minutes"]),
            LATE_THRESHOLD_MINUTES,
            "recorded_delay",
            "brasilia",
            "all",
        ),
        (
            known_time_zone,
            LATE_THRESHOLD_MINUTES,
            "as_built",
            "brasilia",
            "known_time_zone",
        ),
        (
            known_time_zone.assign(hour=local_hour),
            LATE_THRESHOLD_MINUTES,
            "as_built",
            "origin_local",
            "known_time_zone",
        ),
    ]
    tables = []
    for sample, threshold, handling, time_basis, sample_name in variants:
        shares = summarise_shares(
            sample.assign(late=sample["delay_minutes"].gt(threshold)), ["hour"], HOURS
        )
        tables.append(
            shares.reset_index().assign(
                threshold_minutes=threshold,
                date_error_handling=handling,
                time_basis=time_basis,
                sample=sample_name,
            )
        )
    return pd.concat(tables, ignore_index=True), unknown_origins


def analyse_departures(
    departures: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    """Build all analysis tables and collect their methodological metadata."""
    scheduled = departures["scheduled_departure"].dt
    day_codes, days = pd.factorize(scheduled.normalize(), sort=True)
    minute_of_day = scheduled.hour * 60 + scheduled.minute
    flights = departures.assign(
        day_code=day_codes,
        hour=scheduled.hour,
        bin_start=minute_of_day // BIN_WIDTH_MINUTES * BIN_WIDTH_MINUTES,
        month=scheduled.month,
        weekday=scheduled.day_of_week,
        late=departures["delay_minutes"].gt(LATE_THRESHOLD_MINUTES),
    )
    bootstrap_rng, model_rng = np.random.default_rng(RANDOM_SEED).spawn(2)
    weights = day_bootstrap_weights(len(days), bootstrap_rng)
    hourly = share_late_by_hour(flights, weights)
    quantiles = delay_quantiles_by_bin(flights, weights)
    adjusted, coefficients, model = fit_adjusted_shares(
        flights, model_rng, CONFIDENCE_LEVEL
    )
    raw_columns = {
        "share_late": "raw_share_late",
        "bootstrap_lower": "raw_bootstrap_lower",
        "bootstrap_upper": "raw_bootstrap_upper",
    }
    adjusted = (
        hourly[["hour", *raw_columns]]
        .rename(columns=raw_columns)
        .merge(
            adjusted,
            on="hour",
            how="left",
            validate="one_to_one",
        )
    )
    robustness, unknown_origins = robustness_shares(flights)
    month_hour = summarise_shares(
        flights,
        ["month", "hour"],
        pd.MultiIndex.from_product([range(1, 13), HOURS], names=["month", "hour"]),
    )
    tables = {
        "share_late_by_hour": hourly,
        "delay_quantiles_by_bin": quantiles,
        "adjusted_share_by_hour": adjusted,
        "adjustment_coefficients": coefficients,
        "robustness_share_by_hour": robustness,
        "share_late_by_month_hour": month_hour.reset_index(),
    }
    metadata = {
        "constants": {
            "late_threshold_minutes": LATE_THRESHOLD_MINUTES,
            "bin_width_minutes": BIN_WIDTH_MINUTES,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "confidence_level": CONFIDENCE_LEVEL,
            "random_seed": RANDOM_SEED,
            "parameter_draws": PARAMETER_DRAWS,
            "upper_delay_quantile": UPPER_DELAY_QUANTILE,
            "quantile_method": QUANTILE_METHOD,
            "robustness_thresholds_minutes": ROBUSTNESS_THRESHOLDS,
            "source_time_zone": SOURCE_TIME_ZONE,
        },
        "calendar_days": len(days),
        "model": model,
        "origin_local_time": {
            "excluded_airports": unknown_origins,
            "excluded_departures": sum(unknown_origins.values()),
        },
    }
    return tables, metadata
