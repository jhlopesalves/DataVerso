"""Crossed host and neighbourhood bootstrap and integer-weighted statistics."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Owen (2007), Annals of Applied Statistics 1(2), pp. 386 to 411.
# Two thousand draws support the two percentile tails at 95% coverage.
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 2_004
CONFIDENCE_LEVEL = 0.95
# Process a block of weights at a time to bound temporary array sizes.
BOOTSTRAP_BATCH = 20
METRICS = ("mdape", "mae_log", "r2_log", "spearman")

type Floats = NDArray[np.float64]
type Weights = NDArray[np.int64]


def crossed_weights(
    hosts: NDArray[np.intp],
    neighbourhoods: NDArray[np.intp],
    host_multiplicity: Weights,
    neighbourhood_multiplicity: Weights,
) -> Weights:
    """Multiply the two independently drawn cluster multiplicities per row."""
    host_weights = host_multiplicity[..., hosts]
    return host_weights * neighbourhood_multiplicity[..., neighbourhoods]


def bootstrap_weights(
    hosts: NDArray[np.intp],
    neighbourhoods: NDArray[np.intp],
    rng: np.random.Generator,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> Iterator[Weights]:
    """Yield blocks of crossed weights for contiguous integer cluster codes."""
    host_count = int(hosts.max()) + 1
    neighbourhood_count = int(neighbourhoods.max()) + 1
    for start in range(0, replicates, BOOTSTRAP_BATCH):
        size = min(BOOTSTRAP_BATCH, replicates - start)
        weights = np.empty((size, len(hosts)), dtype=np.int64)
        for row in weights:
            host_draw = rng.integers(host_count, size=host_count)
            neighbourhood_draw = rng.integers(
                neighbourhood_count, size=neighbourhood_count
            )
            row[:] = crossed_weights(
                hosts,
                neighbourhoods,
                np.bincount(host_draw, minlength=host_count),
                np.bincount(neighbourhood_draw, minlength=neighbourhood_count),
            )
        yield weights


@dataclass(frozen=True)
class MedianOrder:
    """A reusable sort order for a median under different weights."""

    order: NDArray[np.intp]
    sorted_values: Floats

    @classmethod
    def from_values(cls, values: Floats) -> MedianOrder:
        """Sort the statistic once before drawing the bootstrap weights."""
        order = np.argsort(values)
        return cls(order, values[order])

    def median(self, weights: Weights) -> Floats:
        """Average the middle two order statistics of the replicated sample."""
        cumulative = np.cumsum(weights[:, self.order], axis=1)
        return _middle_values(
            np.broadcast_to(self.sorted_values, cumulative.shape), cumulative
        )


def _middle_values(sorted_values: Floats, cumulative: Weights) -> Floats:
    """Return the median from sorted rows and their cumulative frequencies."""
    total = cumulative[:, -1:]
    low = (cumulative >= (total + 1) // 2).argmax(axis=1)
    high = (cumulative >= total // 2 + 1).argmax(axis=1)
    rows = np.arange(len(cumulative))
    return np.where(
        total[:, 0] > 0,
        (sorted_values[rows, low] + sorted_values[rows, high]) / 2,
        np.nan,
    )


def row_medians(values: Floats, weights: Weights) -> Floats:
    """Compute weighted medians when each replicate has different observations."""
    order = np.argsort(values, axis=1)
    return _middle_values(
        np.take_along_axis(values, order, axis=1),
        np.cumsum(np.take_along_axis(weights, order, axis=1), axis=1),
    )


@dataclass(frozen=True)
class RankOrder:
    """Fixed ordering and tie groups for exact replicated-sample mid-ranks."""

    order: NDArray[np.intp]
    first_in_group: NDArray[np.intp]
    group_by_row: NDArray[np.intp]

    @classmethod
    def from_values(cls, values: Floats) -> RankOrder:
        """Precompute the tie groups before any rows are replicated."""
        order = np.argsort(values)
        sorted_values = values[order]
        starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
        group_by_row = np.empty(len(values), dtype=np.intp)
        group_by_row[order] = np.repeat(
            np.arange(len(starts)), np.diff(np.r_[starts, len(values)])
        )
        return cls(order, starts, group_by_row)

    def centred_ranks(self, weights: Weights) -> Floats:
        """Return exact weighted mid-ranks centred on (total weight + 1) / 2."""
        group_weights = np.add.reduceat(
            weights[:, self.order], self.first_in_group, axis=1
        )
        ends = np.cumsum(group_weights, axis=1)
        # The tied block occupies positions end - weight + 1 through end.
        centred = ends - (group_weights + ends[:, -1:]) / 2
        return centred[:, self.group_by_row]


def weighted_product(weights: Weights, left: Floats, right: Floats) -> Floats:
    """Compute one weighted inner product per replicate without a large temporary."""
    return np.asarray(np.einsum("ij,ij,ij->i", weights, left, right, dtype=np.float64))


@dataclass(frozen=True)
class ResponseBootstrap:
    """Statistics for the target outcomes reused across learners and rungs."""

    weights: Weights
    total: Weights
    sum_of_squares: Floats
    ranks: Floats
    sum_of_rank_squares: Floats

    @classmethod
    def prepare(
        cls, weights: Weights, response: Floats, order: RankOrder
    ) -> ResponseBootstrap:
        """Compute weighted outcome variance and centred mid-ranks once per block."""
        total = weights.sum(axis=1)
        # Centre at the original mean first to avoid subtracting two large terms.
        centred = response - response.mean()
        sum_of_squares = weights @ np.square(centred) - (weights @ centred) ** 2 / total
        ranks = order.centred_ranks(weights)
        return cls(
            weights,
            total,
            sum_of_squares,
            ranks,
            weighted_product(weights, ranks, ranks),
        )


@dataclass(frozen=True)
class ErrorMetrics:
    """Per-listing averages over model seeds and reusable metric orders."""

    prediction: Floats
    signed: Floats
    absolute: Floats
    percentage: Floats
    squared: Floats
    percentage_order: MedianOrder
    rank_order: RankOrder

    @classmethod
    def from_predictions(cls, response: Floats, predictions: Floats) -> ErrorMetrics:
        """Average errors per listing before evaluating the metric across listings."""
        residual = predictions - response[:, None]
        prediction = predictions.mean(axis=1)
        percentage = np.abs(np.expm1(residual)).mean(axis=1)
        return cls(
            prediction,
            residual.mean(axis=1),
            np.abs(residual).mean(axis=1),
            percentage,
            np.square(residual).mean(axis=1),
            MedianOrder.from_values(percentage),
            RankOrder.from_values(prediction),
        )

    def evaluate(self, sample: ResponseBootstrap) -> Floats:
        """Return mdape, mean absolute log error, log R-squared and Spearman."""
        weights = sample.weights
        ranks = self.rank_order.centred_ranks(weights)
        rank_covariance = weighted_product(weights, ranks, sample.ranks)
        rank_variance = weighted_product(weights, ranks, ranks)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.column_stack(
                (
                    self.percentage_order.median(weights),
                    (weights @ self.absolute) / sample.total,
                    1 - (weights @ self.squared) / sample.sum_of_squares,
                    rank_covariance
                    / np.sqrt(rank_variance * sample.sum_of_rank_squares),
                )
            )


def transfer_level_shape(
    ratio: Floats, shift_order: MedianOrder, weights: Weights
) -> tuple[Floats, Floats]:
    """Return the log shift and mdape after subtracting it from every seed.

    The shift is estimated from the target city's labels in each replicate.
    This is a descriptive decomposition and cannot correct predictions on
    unlabelled listings in a new city.
    """
    level = shift_order.median(weights)
    # The ratio matrix contains exp(prediction minus outcome), by seed. Compute
    # each seed's absolute percentage error after removing the common shift.
    scale = np.exp(-level[:, None])
    shifted = np.zeros((len(weights), ratio.shape[0]), dtype=np.float64)
    for seed_ratio in ratio.T:
        shifted += np.abs(scale * seed_ratio - 1)
    shifted /= ratio.shape[1]
    return level, row_medians(shifted, weights)


def interval(values: Floats) -> tuple[float, float, float]:
    """Return the unweighted estimate and percentile limits of the bootstrap."""
    tail = (1 - CONFIDENCE_LEVEL) / 2
    lower, upper = np.quantile(values[1:], [tail, 1 - tail])
    return float(values[0]), float(lower), float(upper)
