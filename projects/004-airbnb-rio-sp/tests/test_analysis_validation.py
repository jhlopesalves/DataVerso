"""Check held-out units and exact integer-weighted bootstrap statistics."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr  # type: ignore[import-untyped]

from analysis.bootstrap import (
    ErrorMetrics,
    MedianOrder,
    RankOrder,
    ResponseBootstrap,
    crossed_weights,
    simultaneous_bands,
    transfer_level_shape,
    weighted_rec_shares,
)
from analysis.fit import test_splits as splits
from analysis.study import FOLDS, GROUPS, SEEDS
from analysis.summarise import (
    GAP_CONTRASTS,
    _differences,
    _gap_changes,
    _model_differences,
    evaluate_city,
)


@pytest.mark.parametrize("rung", [1, 2, 3, 4])
@pytest.mark.parametrize("seed", SEEDS)
def test_every_listing_is_held_out_once(rung: int, seed: int) -> None:
    """Check disjoint held-out units and exact test coverage for each city."""
    listings = pd.DataFrame(
        [
            (city, "host_" + str(i % 23), "area_" + str(i % 13))
            for city, size in (("rio", 134), ("sp", 113))
            for i in range(size)
        ],
        columns=["city", "host_id", "neighbourhood_cleansed"],
    )
    for city in ("rio", "sp"):
        held_out: list[int] = []
        for train, test in splits(listings, city, rung, seed, FOLDS):
            assert not set(train) & set(test)
            if rung in GROUPS:
                group = GROUPS[rung]
                assert set(listings.iloc[train][group]).isdisjoint(
                    listings.iloc[test][group]
                )
            assert listings.iloc[test]["city"].eq(city).all()
            assert listings.iloc[train]["city"].eq(city).all() == (rung != 4)
            held_out.extend(test)
        assert sorted(held_out) == np.flatnonzero(listings["city"].eq(city)).tolist()


def test_crossed_multiplicities_multiply() -> None:
    """Each listing receives its independent host and neighbourhood multiplicities."""
    np.testing.assert_array_equal(
        crossed_weights(
            np.array([0, 1, 0, 1]),
            np.array([1, 0, 0, 2]),
            np.array([2, 0]),
            np.array([3, 2, 0]),
        ),
        [4, 0, 6, 0],
    )


@pytest.mark.parametrize("multiplicities", [[1, 1, 1, 1, 1, 1], [2, 0, 2, 1, 0, 1]])
def test_weighted_metrics_match_integer_replication(multiplicities: list[int]) -> None:
    """Compare all four metrics to direct computations on replicated rows."""
    response = np.array([0.5, 1.2, 1.2, 4.0, 1.5, 3.0])
    prediction = np.array([0.6, 0.6, 2.0, 4.1, 2.0, 4.1])
    weights = np.asarray([multiplicities], dtype=np.int64)
    stats = ResponseBootstrap.prepare(
        weights, response, RankOrder.from_values(response)
    )
    values = ErrorMetrics.from_predictions(response, prediction[:, None]).evaluate(
        stats
    )
    repeated_y = np.repeat(response, multiplicities)
    repeated_prediction = np.repeat(prediction, multiplicities)
    residual = repeated_prediction - repeated_y
    expected = [
        np.median(np.abs(np.expm1(residual))),
        np.mean(np.abs(residual)),
        1 - np.mean(residual**2) / np.var(repeated_y),
        spearmanr(repeated_y, repeated_prediction).statistic,
    ]
    np.testing.assert_allclose(values[0], expected, atol=1e-14)
    np.testing.assert_allclose(
        MedianOrder.from_values(response).median(weights), np.median(repeated_y)
    )


def test_transfer_recovers_a_constant_shift() -> None:
    """An offset changes the level by that offset and leaves centred errors equal."""
    residual = np.array([[-0.2, -0.1], [-0.1, -0.2], [0.1, 0.2], [0.2, 0.1]])
    weights = np.array([[1, 1, 1, 1], [3, 0, 2, 1]], dtype=np.int64)
    initial_level, initial_shape = transfer_level_shape(
        np.exp(residual), MedianOrder.from_values(residual.mean(axis=1)), weights
    )
    shift = 0.7
    shifted = residual + shift
    level, shape = transfer_level_shape(
        np.exp(shifted), MedianOrder.from_values(shifted.mean(axis=1)), weights
    )
    assert level[0] == pytest.approx(shift)
    np.testing.assert_allclose(level - initial_level, shift)
    np.testing.assert_allclose(shape, initial_shape)


def test_simultaneous_rec_bands_are_nested() -> None:
    """Higher simultaneous coverage widens the band at every margin."""
    differences = np.array([[0.1, 0.2], [0.0, 0.1], [0.2, 0.2], [0.13, 0.35]])
    _, _, lower, upper = simultaneous_bands(differences)
    assert (np.diff(lower, axis=0) < 0).all()
    assert (np.diff(upper, axis=0) > 0).all()


def test_single_margin_rec_band_matches_studentised_quantile() -> None:
    """With one margin, the maximum is the single absolute statistic."""
    differences = np.array([[0.1], [0.0], [0.18], [0.25], [0.12]])
    _, critical, lower, upper = simultaneous_bands(differences)
    estimate = differences[0, 0]
    replicates = differences[1:, 0]
    se = replicates.std(ddof=1)
    expected = np.quantile(np.abs(replicates - estimate) / se, 0.95)
    assert critical[-1] == pytest.approx(expected)
    assert lower[-1, 0] == pytest.approx(estimate - expected * se)
    assert upper[-1, 0] == pytest.approx(estimate + expected * se)


def test_simultaneous_rec_band_at_zero_standard_error() -> None:
    """A constant replicate margin has no width and does not affect sup-t."""
    differences = np.array([[0.2, 0.1], [0.1, 0.0], [0.1, 0.16], [0.1, 0.21]])
    se, critical, lower, upper = simultaneous_bands(differences)
    assert se[0] == 0
    np.testing.assert_array_equal(lower[:, 0], differences[0, 0])
    np.testing.assert_array_equal(upper[:, 0], differences[0, 0])
    np.testing.assert_array_equal(critical, simultaneous_bands(differences[:, 1:])[1])


def test_weighted_rec_shares_agree_with_direct_counts() -> None:
    """Check unit and replicated shares, including errors exactly at a margin."""
    errors = np.array([0.20, 0.13, 0.20, 0.50])
    margins = np.array([0.0, 0.13, 0.20, 0.80])
    weights = np.array([[1, 1, 1, 1], [0, 2, 1, 3]], dtype=np.int64)
    shares = weighted_rec_shares(MedianOrder.from_values(errors), margins, weights)
    np.testing.assert_array_equal(shares[0], (errors[:, None] <= margins).mean(axis=0))
    repeated = np.repeat(errors, weights[1])
    np.testing.assert_array_equal(
        shares[1], (repeated[:, None] <= margins).mean(axis=0)
    )


@pytest.fixture
def sample() -> pd.DataFrame:
    """Forty listings whose seven hosts and five neighbourhoods cross."""
    size = 40
    return pd.DataFrame(
        {
            "city": "rio",
            "host_id": [f"host_{i % 7}" for i in range(size)],
            "neighbourhood_cleansed": [f"area_{i % 5}" for i in range(size)],
            "log_price": np.random.default_rng(4).normal(5, 0.6, size),
        }
    )


def test_paired_contrasts_share_replicates(sample: pd.DataFrame) -> None:
    """Identical predictions differ by zero in every replicate, and signs hold."""
    rng = np.random.default_rng(5)
    size = len(sample)
    response = sample["log_price"].to_numpy()
    lgbm = response[:, None] + rng.normal(0, 0.3, (size, 2))
    ridge = response[:, None] + rng.normal(0.1, 0.4, (size, 2))
    predictions = {("lgbm", rung): lgbm for rung in (1, 2, 3, 4)}
    predictions |= {("lgbm_coords", rung): lgbm for rung in (1, 2, 3)}
    predictions |= {("ridge", rung): ridge + 0.05 * rung for rung in (1, 2, 3, 4)}
    summaries = evaluate_city(sample, predictions, report_transfer=False)
    limits = ["estimate", "lower", "upper"]

    models = _model_differences("rio", summaries)
    assert sorted(
        set(zip(models["model"], models["baseline_model"], models["rung"], strict=True))
    ) == [("lgbm", "ridge", rung) for rung in (1, 2, 3, 4)] + [
        ("lgbm_coords", "lgbm", rung) for rung in (1, 2, 3)
    ]
    models = models.set_index(["model", "baseline_model", "rung", "metric"])
    assert (models.loc[("lgbm_coords", "lgbm"), limits].to_numpy() == 0).all()
    absolute = {
        name: np.abs(values - response[:, None]).mean(axis=1).mean()
        for name, values in (("lgbm", lgbm), ("ridge", ridge + 0.2))
    }
    assert models.loc[("lgbm", "ridge", 4, "mae_log"), "estimate"] == pytest.approx(
        absolute["lgbm"] - absolute["ridge"]
    )

    rungs = _differences("rio", summaries)
    city_step = rungs.loc[rungs["higher_rung"].eq(4) & rungs["lower_rung"].eq(3)]
    assert sorted(set(city_step["model"])) == ["lgbm", "ridge"]
    city_step = city_step.set_index(["model", "metric"])
    assert (city_step.loc["lgbm", limits].to_numpy() == 0).all()
    lower_step = np.abs(ridge + 0.15 - response[:, None]).mean()
    assert city_step.loc[("ridge", "mae_log"), "estimate"] == pytest.approx(
        absolute["ridge"] - lower_step
    )


def test_gap_changes_vanish_for_identical_models(sample: pd.DataFrame) -> None:
    """Equal predictions give a zero gap on every rung, so every change is zero."""
    response = sample["log_price"].to_numpy()
    shifts = np.random.default_rng(6).normal(0, 0.3, (len(sample), 2))
    predictions = {
        (model, rung): response[:, None] + rung * shifts
        for model in ("lgbm", "ridge")
        for rung in (1, 2, 3, 4)
    }
    changes = _gap_changes(
        "rio", evaluate_city(sample, predictions, report_transfer=False)
    )
    assert len(changes) == len(GAP_CONTRASTS) * changes["metric"].nunique()
    assert (changes[["estimate", "lower", "upper"]].to_numpy() == 0).all()
