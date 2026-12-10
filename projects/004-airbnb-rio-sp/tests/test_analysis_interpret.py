"""Check the attribution identities, grouped permutation and accumulated effects."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from analysis.interpret import (
    Attribution,
    accumulated_local_effects,
    disagreement_parts,
    permute_columns,
    predict_mean,
    transfer_attribution,
    tree_shap,
    variance_shares,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    """Sixty listings with a count, a missing-prone score and a category."""
    rng = np.random.default_rng(7)
    size = 60
    score = rng.normal(4.5, 0.3, size)
    score[::9] = np.nan
    return pd.DataFrame(
        {
            "rooms": rng.integers(1, 5, size).astype(np.float64),
            "score": score,
            "kind": pd.Categorical(rng.choice(["home", "room", "hotel"], size)),
        }
    )


def test_contributions_reproduce_seed_averaged_predictions(
    frame: pd.DataFrame,
) -> None:
    """Seed-averaged contributions plus the expected value give the mean prediction."""
    price = 5 + 0.3 * frame["rooms"] + frame["kind"].cat.codes * 0.2
    boosters = [
        LGBMRegressor(
            n_estimators=20,
            num_leaves=4,
            min_child_samples=5,
            subsample=0.8,
            subsample_freq=1,
            random_state=seed,
            verbose=-1,
        )
        .fit(frame, price)
        .booster_
        for seed in (1, 2)
    ]
    attribution = Attribution.from_seeds(
        [tree_shap(booster, frame)[0] for booster in boosters], frame
    )
    np.testing.assert_allclose(
        attribution.prediction, predict_mean(boosters, frame), atol=1e-12
    )


def test_transfer_decomposition_is_exact() -> None:
    """Parts sum to the disagreement per listing, and variance shares to one."""
    rng = np.random.default_rng(8)
    # More features than are itemised, so that some are pooled.
    size, features = 50, 20
    names = [f"feature_{number}" for number in range(features)]
    source, target = (
        Attribution(
            pd.DataFrame(rng.normal(0, 0.3, (size, features)), columns=names), base
        )
        for base in (5.9, 5.6)
    )
    families = pd.Series(
        [("a", "b", "c")[number % 3] for number in range(features)], index=names
    )
    base_gap, parts = disagreement_parts(source, target, families)
    np.testing.assert_allclose(
        base_gap + parts.sum(axis=1), source.prediction - target.prediction, atol=1e-12
    )
    weights = rng.integers(0, 3, (4, size)).astype(np.float64)
    shares = variance_shares(weights, parts.to_numpy(), parts.sum(axis=1).to_numpy())
    np.testing.assert_allclose(shares.sum(axis=1), 1, atol=1e-12)

    sample = pd.DataFrame(
        {
            "host_id": [f"host_{number % 9}" for number in range(size)],
            "neighbourhood_cleansed": [f"area_{number % 4}" for number in range(size)],
        }
    )
    table = transfer_attribution(sample, source, target, families)
    scope = table["scope"].to_numpy()
    level = table["level_estimate"].to_numpy(dtype=np.float64)
    share = table["share_estimate"].to_numpy(dtype=np.float64)
    base, total = level[table["component"].isin(["base", "total"]).to_numpy()]
    assert total == pytest.approx(np.mean(source.prediction - target.prediction))
    for name in ("family", "feature"):
        assert base + level[scope == name].sum() == pytest.approx(total)
        assert share[scope == name].sum() == pytest.approx(1)


def test_grouped_permutation_moves_a_family_together(frame: pd.DataFrame) -> None:
    """One shared order moves every family column; the other columns stay put."""
    order = np.random.default_rng(9).permutation(len(frame))
    permuted = permute_columns(frame, ["rooms", "kind"], order)
    for column in ("rooms", "kind"):
        np.testing.assert_array_equal(
            permuted[column].to_numpy(), frame[column].to_numpy()[order]
        )
    pd.testing.assert_series_equal(permuted["score"], frame["score"])
    pd.testing.assert_series_equal(permuted.dtypes, frame.dtypes)


def test_ale_recovers_an_additive_function(frame: pd.DataFrame) -> None:
    """For f = 2 * rooms + g(score), the centred ALE of rooms is 2 * (rooms - mean)."""
    correlated = frame.assign(score=frame["score"] + 0.2 * frame["rooms"])

    def predict(rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(2 * rows["rooms"] + np.sin(rows["score"].fillna(0)))

    curve = accumulated_local_effects(predict, correlated, "rooms")
    np.testing.assert_allclose(
        curve["ale"], 2 * (curve["value"] - correlated["rooms"].mean()), atol=1e-12
    )
    np.testing.assert_array_equal(
        curve["listings"], correlated["rooms"].value_counts().sort_index()
    )
