"""Check day resampling, hourly summaries and model standardisation."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from analysis.adjustment import fit_adjusted_shares
from analysis.hour_effect import (
    CONFIDENCE_LEVEL,
    LATE_THRESHOLD_MINUTES,
    day_bootstrap_weights,
    delay_quantiles_by_bin,
    share_late_by_hour,
)


@pytest.mark.parametrize(
    ("outcomes", "expected"),
    [
        ([False, False, True, True], [0.0, 1.0]),
        ([False, True, False, True], [0.5, 0.5]),
    ],
    ids=["variation-between-days", "identical-days"],
)
def test_bootstrap_resamples_days_reproducibly(
    outcomes: list[bool], expected: list[float]
) -> None:
    """The same pooled share has different uncertainty with different days."""
    flights = pd.DataFrame({"day_code": [0, 0, 1, 1], "hour": 5, "late": outcomes})
    first = share_late_by_hour(
        flights, day_bootstrap_weights(2, np.random.default_rng(42))
    )
    second = share_late_by_hour(
        flights, day_bootstrap_weights(2, np.random.default_rng(42))
    )
    assert_frame_equal(first, second, check_exact=True)
    interval = first.loc[first["hour"].eq(5), ["bootstrap_lower", "bootstrap_upper"]]
    assert interval.to_numpy().tolist() == [expected]


def test_counts_and_shares_by_scheduled_hour() -> None:
    """Count delays strictly above the threshold and retain empty hours."""
    flights = pd.DataFrame(
        {
            "day_code": [0, 0, 1, 0, 1],
            "hour": [5, 5, 5, 17, 17],
            "delay_minutes": [-10.0, 15.0, 15.1, 31.0, 18.0],
        }
    )
    flights["late"] = flights["delay_minutes"].gt(LATE_THRESHOLD_MINUTES)
    hourly = share_late_by_hour(
        flights, day_bootstrap_weights(2, np.random.default_rng(42))
    ).set_index("hour")
    assert hourly.index.tolist() == list(range(24))
    assert hourly.loc[[0, 5, 17], "departures"].tolist() == [0, 3, 2]
    assert hourly.loc[[0, 5, 17], "late_departures"].tolist() == [0, 1, 2]
    assert hourly["share_late"].isna().loc[0]
    assert hourly.loc[[5, 17], "share_late"].tolist() == [1 / 3, 1.0]


def test_bootstrap_quantile_matches_expanded_day_samples() -> None:
    """The histogram recovers the linear p90 of each replicated flight sample."""
    delays = np.array([-5.0, 1.0, 12.0, 12.0, 24.5])
    day_codes = np.array([0, 0, 1, 1, 2])
    flights = pd.DataFrame(
        {"day_code": day_codes, "bin_start": 300, "delay_minutes": delays}
    )
    weights = np.array([[2.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 2.0]])
    explicit_p90 = [
        np.quantile(np.repeat(delays, row[day_codes].astype(int)), 0.9)
        for row in weights
    ]
    output = delay_quantiles_by_bin(flights, weights).set_index("bin_start").loc[300]
    assert output["departures"] == len(delays)
    assert output["median_delay_minutes"] == np.median(delays)
    assert output["p90_delay_minutes"] == np.quantile(delays, 0.9)
    assert_allclose(
        output[["p90_bootstrap_lower", "p90_bootstrap_upper"]].to_numpy(dtype=float),
        np.quantile(explicit_p90, [0.025, 0.975]),
    )


def test_standardised_hour_only_matches_raw_share() -> None:
    """An hour-only model reproduces the observed rate for every fitted hour."""
    day_hours = [
        (0, 5, [False, False, True]),
        (1, 5, [False, False]),
        (2, 5, [True, True, False]),
        (0, 17, [True, True, True]),
        (1, 17, [False, False]),
        (2, 17, [True, False]),
    ]
    flights = pd.DataFrame(
        [(day, hour, late) for day, hour, outcomes in day_hours for late in outcomes],
        columns=["day_code", "hour", "late"],
    )
    adjusted, diagnostics = fit_adjusted_shares(
        flights, np.random.default_rng(42), CONFIDENCE_LEVEL, factors=()
    )
    raw = flights.groupby("hour")["late"].mean()
    assert diagnostics["converged"] is True
    assert_allclose(adjusted.set_index("hour")["adjusted_share_late"], raw, atol=1e-8)
