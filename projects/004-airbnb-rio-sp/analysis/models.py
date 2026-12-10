"""Fixed baselines for median price prediction on the log scale."""

from typing import TypedDict

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer  # type: ignore[import-untyped]
from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
from sklearn.linear_model import RidgeCV  # type: ignore[import-untyped]
from sklearn.pipeline import make_pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # type: ignore[import-untyped]

from analysis.features import CATEGORICAL
from analysis.study import LIGHTGBM_THREADS

MODELS = ("lgbm", "ridge", "lgbm_coords")
RIDGE_ALPHAS = np.logspace(-2, 3, 11)


class LightGBMParameters(TypedDict):
    """Declared LightGBM parameters shared by the fit and the run manifest."""

    objective: str
    n_estimators: int
    learning_rate: float
    num_leaves: int
    min_child_samples: int
    subsample: float
    subsample_freq: int
    colsample_bytree: float
    reg_lambda: float
    verbose: int


LGBM_PARAMETERS: LightGBMParameters = {
    "objective": "l1",
    "n_estimators": 1_000,
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "verbose": -1,
}


def fit_predict(
    model: str,
    seed: int,
    train: pd.DataFrame,
    log_price: NDArray[np.float64],
    test: pd.DataFrame,
) -> NDArray[np.float64]:
    """Fit a fresh estimator to a training fold and predict held-out log prices.

    LightGBM's L1 objective estimates the conditional median of log price.
    Exponentiation preserves the median and requires no retransformation bias
    correction. Absolute log loss aligns with the headline's absolute
    multiplicative errors and limits the influence of extreme prices.
    """
    if model == "ridge":
        numeric = [name for name in train.columns if name not in CATEGORICAL]
        preprocessing = ColumnTransformer(
            [
                (
                    "numeric",
                    make_pipeline(
                        SimpleImputer(
                            strategy="median",
                            add_indicator=True,
                            keep_empty_features=True,
                        ),
                        StandardScaler(),
                    ),
                    numeric,
                ),
                (
                    "categories",
                    OneHotEncoder(handle_unknown="ignore"),
                    list(CATEGORICAL),
                ),
            ]
        )
        estimator = make_pipeline(preprocessing, RidgeCV(alphas=RIDGE_ALPHAS))
    else:
        estimator = LGBMRegressor(
            **LGBM_PARAMETERS, random_state=seed, n_jobs=LIGHTGBM_THREADS
        )
    estimator.fit(train, log_price)
    return np.asarray(estimator.predict(test), dtype=np.float64)
