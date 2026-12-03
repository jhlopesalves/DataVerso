"""Check day resampling and hourly delay summaries."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from analysis.hour_effect import (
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
    """Weighted p90 agrees with explicit replication, including zero weights."""
    delays = np.array([-5.0, 1.0, 12.0, 12.0, 24.5])
    day_codes = np.array([0, 0, 1, 1, 2])
    flights = pd.DataFrame(
        {"day_code": day_codes, "bin_start": 300, "delay_minutes": delays}
    )
    weights = np.array([[2.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 2.0]])
    explicit_p90 = [
        np.quantile(
            np.repeat(delays, row[day_codes].astype(int)), 0.9, method="inverted_cdf"
        )
        for row in weights
    ]
    output = delay_quantiles_by_bin(flights, weights).set_index("bin_start").loc[300]
    assert output["departures"] == len(delays)
    assert output["median_delay_minutes"] == np.quantile(
        delays, 0.5, method="inverted_cdf"
    )
    assert output["p90_delay_minutes"] == np.quantile(
        delays, 0.9, method="inverted_cdf"
    )
    assert_allclose(
        output[["p90_bootstrap_lower", "p90_bootstrap_upper"]].to_numpy(dtype=float),
        np.quantile(explicit_p90, [0.025, 0.975]),
    )
