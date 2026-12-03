"""Fit and standardise the day-clustered binomial model."""

import logging
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit  # type: ignore[import-untyped]
from statsmodels.genmod.families import Binomial  # type: ignore[import-untyped]
from statsmodels.genmod.generalized_linear_model import GLM  # type: ignore[import-untyped]

# Simulate the adjusted shares' uncertainty from the clustered covariance.
PARAMETER_DRAWS = 1_000


def fit_adjusted_shares(
    flights: pd.DataFrame,
    rng: np.random.Generator,
    confidence_level: float,
    *,
    factors: tuple[str, ...] = ("origin", "airline", "month", "weekday"),
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit an additive logistic model and standardise each hour to all flights.

    Parameters
    ----------
    flights
        One row per departure, with hour, binary lateness, day codes and
        adjustment factors.
    rng
        Random generator for the coefficient draws.
    confidence_level
        Coverage of the percentile interval from the simulated shares.
    factors
        Categorical main effects in addition to hour.

    Returns
    -------
    tuple
        Adjusted shares with pointwise intervals, and model diagnostics.
    """
    predictors = ["hour", *factors]
    model_data = flights[["day_code", "late", *predictors]].copy()
    if model_data.isna().any(axis=None):
        raise ValueError("The binomial GLM requires complete model data")
    origin_counts = (
        model_data.groupby("origin")["late"].agg(["size", "sum"])
        if "origin" in factors
        else pd.DataFrame(columns=["size", "sum"])
    )
    pure_origins = origin_counts["sum"].eq(0) | origin_counts["sum"].eq(
        origin_counts["size"]
    )
    minimum_origin_count = None
    pooled_origins: dict[str, int] = {}
    if pure_origins.any():
        # An origin with only one outcome separates the logit. Pool every
        # origin no larger than the largest such level using one count rule.
        minimum_origin_count = int(origin_counts.loc[pure_origins, "size"].max()) + 1
        rare = origin_counts.loc[origin_counts["size"].lt(minimum_origin_count), "size"]
        pooled_origins = {str(origin): int(count) for origin, count in rare.items()}
        model_data["origin"] = model_data["origin"].replace(
            dict.fromkeys(pooled_origins, "other")
        )
        pooled_late = model_data.loc[model_data["origin"].eq("other"), "late"]
        if pooled_late.nunique() != 2:
            raise ValueError("The pooled origin level still has only one outcome")

    # A two-column binomial response preserves the Bernoulli likelihood up
    # to a constant, and the score within each day is unchanged by grouping.
    groups = model_data.groupby(["day_code", *predictors], as_index=False)["late"].agg(
        departures="size", late_departures="sum"
    )
    dummies = pd.get_dummies(groups[predictors], columns=predictors, drop_first=True)
    design = np.ones((len(groups), 1 + len(dummies.columns)))
    design[:, 1:] = dummies.to_numpy()
    response = np.column_stack(
        (groups["late_departures"], groups["departures"] - groups["late_departures"])
    )
    started = perf_counter()
    fit = GLM(response, design, family=Binomial()).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups["day_code"].to_numpy(), "use_correction": False},
    )
    fit_seconds = perf_counter() - started
    if not fit.converged:
        raise RuntimeError("The day-clustered binomial GLM did not converge")
    logging.getLogger(__name__).info("Binomial GLM converged in %.2f s", fit_seconds)

    # Apply the CRV1 correction using the number of departures, since
    # statsmodels otherwise uses the number of grouped likelihood rows.
    params = np.asarray(fit.params, dtype=np.float64)
    day_count = model_data["day_code"].nunique()
    n_flights = len(model_data)
    covariance = np.asarray(fit.cov_params(), dtype=np.float64) * (
        day_count / (day_count - 1) * (n_flights - 1) / (n_flights - len(params))
    )
    draws = rng.multivariate_normal(
        params, covariance, size=PARAMETER_DRAWS, check_valid="raise", method="eigh"
    )
    # The first column is the point estimate. The remaining columns propagate
    # the joint uncertainty for the same empirical covariate distribution.
    coefficients = np.vstack((params, draws)).T
    hours = sorted(groups["hour"].unique())
    patterns = (
        groups.groupby(list(factors), as_index=False)["departures"].sum()
        if factors
        else pd.DataFrame({"departures": [n_flights]})
    )
    reference_design = pd.get_dummies(
        patterns.assign(hour=hours[0])[predictors], columns=predictors, drop_first=True
    ).reindex(columns=dummies.columns, fill_value=False)
    logits = reference_design.to_numpy(dtype=np.float64) @ coefficients[1:]
    logits += coefficients[0]
    weights = patterns["departures"].to_numpy(dtype=np.float64) / n_flights
    tail = (1 - confidence_level) / 2
    column_indices = {column: index for index, column in enumerate(dummies.columns, 1)}
    estimates = []
    for hour in hours:
        # With no interactions, changing hour adds the same logit shift to
        # every covariate pattern. Weight the probabilities by flight count.
        column = f"hour_{hour}"
        offset = (
            coefficients[column_indices[column]] if column in column_indices else 0.0
        )
        shares = weights @ expit(logits + offset)
        lower, upper = np.quantile(shares[1:], [tail, 1 - tail])
        estimates.append((hour, shares[0], lower, upper))

    adjusted = pd.DataFrame(
        estimates,
        columns=["hour", "adjusted_share_late", "adjusted_lower", "adjusted_upper"],
    )
    return adjusted, {
        "departures": n_flights,
        "grouped_binomial_rows": len(groups),
        "parameters": len(params),
        "converged": bool(fit.converged),
        "iterations": int(fit.fit_history["iteration"]),
        "origin_levels_before_pooling": len(origin_counts),
        "origin_levels_in_model": model_data["origin"].nunique()
        if "origin" in factors
        else 0,
        "minimum_departures_for_unpooled_origin": minimum_origin_count,
        "pooled_origins": pooled_origins,
    }
