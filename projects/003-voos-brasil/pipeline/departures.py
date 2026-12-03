"""Population selection and departure-delay calculations."""

from typing import TypedDict

import pandas as pd

from pipeline.schema import AUDIT_COLUMNS

MINUTES_PER_DAY = 24 * 60
ORDINARY_DELAY_QUANTILES = [0.0005, 0.9995]


class DateErrorSummary(TypedDict):
    """Counts and delay bounds from the provisional correction rule."""

    ordinary_range_minutes: list[float]
    corrected: int
    dropped: int


def select_population(
    flights: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Select domestic regular passenger flights that departed.

    Parameters
    ----------
    flights
        Normalised and validated flight records.

    Returns
    -------
    tuple
        Selected departures and the cumulative record count after each
        population filter.
    """
    # Population criteria based on ANAC's flight classification codes.
    conditions = {
        "domestic passenger line (N)": flights["line_type"].eq("N"),
        "regular flight (DI 0)": flights["di_code"].eq("0"),
        "realised": flights["status"].eq("REALIZADO"),
        "scheduled departure known": flights["scheduled_departure"].notna(),
    }

    in_population = pd.Series(True, index=flights.index)
    population_steps = {"all rows": len(flights)}

    for label, condition in conditions.items():
        # Cumulative intersection: a row must satisfy every preceding condition.
        in_population &= condition
        population_steps[label] = int(in_population.sum())

    return flights.loc[in_population], population_steps


def calculate_delays(departures: pd.DataFrame) -> pd.DataFrame:
    """Add signed departure delays in minutes without modifying the input.

    Positive values indicate late departures; negative values indicate early
    departures. The complete timedelta is used, including calendar-day gaps.
    """
    delay = departures["actual_departure"] - departures["scheduled_departure"]

    return departures.assign(
        delay_minutes=delay.dt.total_seconds() / 60,
    )


def correct_date_errors(
    departures: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, DateErrorSummary]:
    """Apply the existing heuristic for suspected whole-day date errors.

    Flag delays whose nearest whole-day displacement is non-zero. Subtract
    that displacement and retain flagged observations only when their
    residual delays fall within the central 99.9% quantile interval of
    unflagged delays.

    Parameters
    ----------
    departures
        Selected flight records containing recorded departure delays and
        unique row indices inherited from ingestion.

    Returns
    -------
    tuple
        Cleaned departures, an audit of all flagged observations, and
        correction statistics for the build manifest.

    Notes
    -----
    This heuristic does not establish that flagged observations contain
    genuine date errors. Original timestamps are preserved, so corrected
    delays may differ from those implied by the recorded timestamps.
    """
    recorded_delay = departures["delay_minutes"]

    # Estimate the nearest whole-day displacement for each recorded delay.
    days_off = (recorded_delay / MINUTES_PER_DAY).round()
    flagged = days_off.ne(0)

    # Estimate plausibility bounds from the unflagged reference population.
    low, high = (
        recorded_delay.loc[~flagged]
        .quantile(ORDINARY_DELAY_QUANTILES, interpolation="linear")
        .to_list()
    )

    corrected_delay = recorded_delay - days_off * MINUTES_PER_DAY

    # Only flagged observations are subject to the residual-delay bounds.
    implausible = flagged & ~corrected_delay.between(low, high)
    kept = ~implausible

    # Match the mask on both sides of each assignment so pandas preserves
    # the selected index even when no rows match.
    date_errors = departures.loc[flagged, AUDIT_COLUMNS].assign(
        recorded_delay_minutes=recorded_delay.loc[flagged],
        days_off=days_off.loc[flagged],
        corrected_delay_minutes=corrected_delay.loc[flagged],
        kept=kept.loc[flagged],
    )

    cleaned = departures.loc[kept].assign(
        delay_minutes=corrected_delay.loc[kept],
        date_corrected=flagged.loc[kept],
    )

    summary: DateErrorSummary = {
        "ordinary_range_minutes": [low, high],
        "corrected": int((flagged & kept).sum()),
        "dropped": int(implausible.sum()),
    }

    return cleaned, date_errors, summary
