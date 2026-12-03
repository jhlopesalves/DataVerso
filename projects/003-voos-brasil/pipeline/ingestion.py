"""Parse and validate each ANAC VRA file before concatenation."""

from pathlib import Path

import pandas as pd

from pipeline.schema import COLUMNS, TIME_COLUMNS


def read_vra_files(
    raw_dir: Path,
    file_names: list[str],
    *,
    preserve_timestamp_text: bool = False,
) -> pd.DataFrame:
    """Load validated flight records in the supplied file and source row order.

    The duplicate audit requests the four parsed CSV timestamp fields before
    conversion so it can compare original record contents.
    """
    if not file_names:
        raise ValueError("No VRA source files supplied")

    expected_columns = list(COLUMNS)
    frames: list[pd.DataFrame] = []
    for file_name in file_names:
        try:
            source = pd.read_csv(
                raw_dir / file_name,
                sep=";",
                skiprows=1,
                encoding="utf-8-sig",
                dtype=str,
                keep_default_na=False,
                na_values=["null"],
            )
            if source.columns.tolist() != expected_columns:
                raise ValueError(f"Unexpected VRA header: {source.columns.tolist()}")
            # An extra field can make pandas infer an index even with a valid header.
            if not isinstance(source.index, pd.RangeIndex):
                raise ValueError("Unexpected VRA row width")

            flights = normalise_schema(source)
            validate_contract(flights)
            flights["source_file"] = file_name
            if preserve_timestamp_text:
                for original, name in COLUMNS.items():
                    if name in TIME_COLUMNS:
                        flights[f"source_{name}"] = source[original]
        except ValueError as error:
            raise ValueError(f"{file_name}: {error}") from error

        frames.append(flights)

    return pd.concat(frames, ignore_index=True)


def normalise_schema(flights: pd.DataFrame) -> pd.DataFrame:
    """Rename source columns and parse ISO 8601 timestamps as microseconds."""
    flights = flights.rename(columns=COLUMNS)
    for column in TIME_COLUMNS:
        try:
            flights[column] = pd.to_datetime(
                flights[column], format="ISO8601"
            ).dt.as_unit("us")
        except ValueError as error:
            raise ValueError(f"Invalid timestamp in {column}: {error}") from error

    return flights


def validate_contract(flights: pd.DataFrame) -> None:
    """Require a known status and cancellation exactly when departure is missing."""
    invalid_status = ~flights["status"].isin({"REALIZADO", "CANCELADO"})
    if invalid_status.any():
        unexpected = flights.loc[invalid_status, "status"].unique()
        raise ValueError(f"Unexpected flight statuses: {unexpected.tolist()}")

    cancelled = flights["status"].eq("CANCELADO")
    missing_departure = flights["actual_departure"].isna()
    violations = cancelled.ne(missing_departure)
    if violations.any():
        raise ValueError(
            "Cancellation status and missing actual departure disagree "
            f"in {violations.sum()} rows"
        )
