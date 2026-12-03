"""Population selection and departure-delay calculations."""

from typing import TypedDict

import pandas as pd

from pipeline.schema import AUDIT_COLUMNS

MINUTES_PER_DAY = 24 * 60
# Accept a correction only if it lands on a delay no larger in magnitude than
# 99% of ordinary delays.
ORDINARY_DELAY_MAGNITUDE_QUANTILE = 0.99


class DateErrorSummary(TypedDict):
    """Empirical tolerance and counts of corrected and retained flagged delays."""

    tolerance_minutes: float
    corrected: int
    kept_as_recorded: int


def select_population(
    flights: pd.DataFrame, study_year: int
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Select domestic regular passenger flights that departed.

    Parameters
    ----------
    flights
        Normalised and validated flight records.
    study_year
        Calendar year of the scheduled departures in scope.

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
        f"scheduled in {study_year}": flights["scheduled_departure"].dt.year.eq(
            study_year
        ),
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
    """Classify flagged delays and correct suspected whole-day date errors.

    Flag delays with a non-zero whole-day displacement, rounding ties to even.
    Subtract that displacement if the residual magnitude is at most the 99th
    percentile of unflagged delay magnitudes, using linear interpolation.
    Keep other flagged delays as recorded and classify them as long delays.

    Parameters
    ----------
    departures
        Selected flight records containing recorded departure delays and
        unique row indices inherited from ingestion.

    Returns
    -------
    tuple of pandas.DataFrame, pandas.DataFrame and DateErrorSummary
        All departures, an audit of all flagged observations, and the
        tolerance and classification counts for the build manifest.

    Notes
    -----
    The audit keeps the calendar gap and the original timestamps for
    inspecting agreement between the scheduled and actual flight durations.
    The rule uses only departure-delay arithmetic.
    """
    recorded_delay = departures["delay_minutes"]

    # Estimate the nearest whole-day displacement for each recorded delay.
    days_off = (recorded_delay / MINUTES_PER_DAY).round()
    flagged = days_off.ne(0)

    tolerance = float(
        recorded_delay.loc[~flagged]
        .abs()
        .quantile(ORDINARY_DELAY_MAGNITUDE_QUANTILE, interpolation="linear")
    )

    candidate_delay = recorded_delay - days_off * MINUTES_PER_DAY
    date_corrected = flagged & candidate_delay.abs().le(tolerance)

    flagged_departures = departures.loc[flagged, AUDIT_COLUMNS]
    # Compare the calendar dates independently of the rounded delay.
    calendar_gap = (
        flagged_departures["actual_departure"].dt.normalize()
        - flagged_departures["scheduled_departure"].dt.normalize()
    )
    date_errors = flagged_departures.assign(
        recorded_delay_minutes=recorded_delay.loc[flagged],
        days_off=days_off.loc[flagged],
        candidate_delay_minutes=candidate_delay.loc[flagged],
        calendar_gap_days=calendar_gap.dt.days,
        classification=(
            date_corrected.loc[flagged]
            .map({True: "suspected date error", False: "long delay"})
            .astype("str")
        ),
    )

    cleaned = departures.assign(
        delay_minutes=recorded_delay.mask(date_corrected, candidate_delay),
        recorded_delay_minutes=recorded_delay,
        date_corrected=date_corrected,
    )

    summary: DateErrorSummary = {
        "tolerance_minutes": tolerance,
        "corrected": int(date_corrected.sum()),
        "kept_as_recorded": int((flagged & ~date_corrected).sum()),
    }

    return cleaned, date_errors, summary
