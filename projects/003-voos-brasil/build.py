"""Build the table of domestic regular departures from the raw VRA files.

Run from the project directory with ``uv run python build.py`` after ``collect.py``.
Writes ``data/processed/departures.parquet`` and ``data/processed/manifest.json``.
"""

import json
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
RETRIEVAL_PATH = RAW_DIR / "retrieval.json"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
DEPARTURES_PATH = PROCESSED_DIR / "departures.parquet"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"
DATE_ERRORS_PATH = PROCESSED_DIR / "date_errors.parquet"

# ANAC's column names, in file order, and the English names used from here on.
COLUMNS = {
    "ICAO Empresa Aérea": "airline",
    "Número Voo": "flight_number",
    "Código Autorização (DI)": "di_code",
    "Código Tipo Linha": "line_type",
    "ICAO Aeródromo Origem": "origin",
    "ICAO Aeródromo Destino": "destination",
    "Partida Prevista": "scheduled_departure",
    "Partida Real": "actual_departure",
    "Chegada Prevista": "scheduled_arrival",
    "Chegada Real": "actual_arrival",
    "Situação Voo": "status",
    "Código Justificativa": "justification_code",
}
TIME_COLUMNS = [
    "scheduled_departure",
    "actual_departure",
    "scheduled_arrival",
    "actual_arrival",
]
# Columns kept in the output; line type, DI code, status and justification are
# constant within the population and dropped.
OUTPUT_COLUMNS = [
    "airline",
    "flight_number",
    "origin",
    "destination",
    *TIME_COLUMNS,
    "delay_minutes",
    "date_corrected",
    "source_file",
]
MINUTES_PER_DAY = 24 * 60


def main() -> None:
    """Read, check, select and write the departures, with a manifest.

    Raises
    ------
    ValueError
        If ANAC's header differs from ``COLUMNS``, a timestamp is not ISO 8601, a
        status other than ``REALIZADO`` or ``CANCELADO`` appears, or cancellations
        and missing actual departures disagree on any row.
    """
    # Read exactly the files collect.py recorded, so the manifest's hashes
    # describe the data that was read.
    retrieval = json.loads(RETRIEVAL_PATH.read_text(encoding="utf-8"))
    flights = pd.concat(
        [
            pd.read_csv(
                RAW_DIR / file_name,
                sep=";",
                skiprows=1,  # line 1 is "Atualizado em: <date>"
                encoding="utf-8-sig",
                dtype=str,  # no type guessing: "0781" keeps its zero
                keep_default_na=False,  # "NA" and "N/A" are values here
                na_values=["null"],  # the only missing-value marker
            ).assign(source_file=file_name)
            for file_name in sorted(retrieval)
        ],
        ignore_index=True,
    )

    # The data contract: stop rather than mislabel or misread anything.
    if list(flights.columns[:-1]) != list(COLUMNS):
        raise ValueError(f"unexpected VRA header: {list(flights.columns)}")
    flights = flights.rename(columns=COLUMNS)
    for column in TIME_COLUMNS:
        parsed = pd.to_datetime(flights[column], format="ISO8601")
        flights[column] = parsed.dt.as_unit("us")
    if not flights["status"].isin(["REALIZADO", "CANCELADO"]).all():
        raise ValueError(f"unexpected status: {flights['status'].unique()}")
    cancelled = flights["status"].eq("CANCELADO")
    if not cancelled.equals(flights["actual_departure"].isna()):
        raise ValueError("status and missing actual departure disagree")

    # The population: domestic regular passenger flights that departed
    # (codes from ANAC's IAC 1504), recording the rows left after each step.
    conditions = {
        "domestic passenger line (N)": flights["line_type"].eq("N"),
        "regular flight (DI 0)": flights["di_code"].eq("0"),
        "realised": ~cancelled,
        "scheduled departure known": flights["scheduled_departure"].notna(),
    }
    in_population = pd.Series(True, index=flights.index)
    population_steps = {"all rows": len(flights)}
    for label, condition in conditions.items():
        in_population &= condition
        population_steps[label] = int(in_population.sum())
    departures = flights.loc[in_population].copy()

    # Delay in minutes, positive when late.
    delay = departures["actual_departure"] - departures["scheduled_departure"]
    departures["delay_minutes"] = delay.dt.total_seconds() / 60

    # More than half a day from zero is a whole-day date error: remove the
    # nearest whole number of days, and keep the row only if what remains lies
    # in the range of 99.9% of the delays that needed no correction.
    days_off = (departures["delay_minutes"] / MINUTES_PER_DAY).round()
    corrected = days_off.ne(0)
    low, high = (
        departures.loc[~corrected, "delay_minutes"].quantile([0.0005, 0.9995]).to_list()
    )
    # Every row the rule touches, before and after, kept for the audit.
    audit_columns = [
        "airline",
        "flight_number",
        "origin",
        "destination",
        "scheduled_departure",
        "actual_departure",
        "source_file",
    ]
    date_errors = departures.loc[corrected, audit_columns].assign(
        recorded_delay_minutes=departures["delay_minutes"], days_off=days_off
    )
    departures["delay_minutes"] -= days_off * MINUTES_PER_DAY
    departures["date_corrected"] = corrected
    implausible = corrected & ~departures["delay_minutes"].between(low, high)
    date_errors = date_errors.assign(
        corrected_delay_minutes=departures["delay_minutes"], kept=~implausible
    )
    departures = departures.loc[~implausible, OUTPUT_COLUMNS]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    departures.to_parquet(DEPARTURES_PATH, index=False)
    date_errors.to_parquet(DATE_ERRORS_PATH, index=False)
    # No build time in the manifest: the same raw files give the same manifest,
    # so a diff shows only real changes.
    manifest = {
        "source_files": retrieval,
        "population_steps": population_steps,
        "date_errors": {
            "ordinary_range_minutes": [low, high],
            "corrected": int((corrected & ~implausible).sum()),
            "dropped": int(implausible.sum()),
        },
        "departures": len(departures),
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {key: value for key, value in manifest.items() if key != "source_files"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
