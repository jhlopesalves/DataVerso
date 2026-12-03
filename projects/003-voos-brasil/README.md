# DataVerso 003 — Flight departures in Brazil

The build uses the 2025 monthly files from ANAC's *Voo Regular Ativo* (VRA)
dataset. It selects realised domestic regular passenger flights with a known
scheduled departure. The exploratory notebook reads the two Parquet tables and
the build manifest in `data/processed/`.

## Build and verify locally

Run these commands from this project directory. If `data/raw/` already
contains the 12 monthly CSVs and their `retrieval.json`, start with the build
command. Use `uv run --locked python collect.py 2025` to obtain missing inputs.
A previously collected file is reused after its recorded digest is verified.

```sh
uv sync --locked --group audit
uv run --locked python build.py
uv run --locked --group audit python -m audits.duplicates
uv run --locked --group audit pytest
uv run --locked --group audit mypy
uv run --locked ruff format --check .
uv run --locked ruff check .
```

The retrieval manifest controls which files enter the build. Files are read in
lexicographic filename order, preserving the order of records within each
file. The recorded SHA-256 digest covers the CSV header and records, starting
immediately after ANAC's initial metadata line. Schema and flight-data checks
run on each file before concatenation.

| Output | Contents |
| --- | --- |
| `departures.parquet` | All selected departures, with corrected delays marked by `date_corrected`. |
| `date_errors.parquet` | All flagged departures with original timestamps, recorded and residual delays, estimated day displacement, signed calendar-date gap and classification. |
| `manifest.json` | Source provenance, cumulative population counts, date-error tolerance and classification counts, and output row count. |

The rule divides each recorded delay by 1,440 minutes and rounds to the
nearest integer with ties to even. A non-zero result flags the row. The
tolerance is the 99th percentile of absolute unflagged delays, calculated with
linear interpolation. Subtracting the rounded whole-day displacement gives
the residual delay. When its magnitude is at most the tolerance, the build
classifies the row as `date error` and uses the residual. Otherwise, the build
classifies it as `long delay` and uses the recorded delay. With no unflagged
departures, the manifest records a null tolerance and flagged delays stay as
recorded. The departure table retains every selected row and its original
timestamps. The audit retains its schema even when no rows are flagged.

Calendar-date gaps, close departure times of day and the agreement between
scheduled and actual flight durations support the rule. These patterns
provide evidence at the group level. The classification of any individual
flight remains provisional.

Downloads and build outputs are staged before replacement. Each rename is
atomic. The raw file and retrieval manifest, and the three processed outputs,
are published by separate renames. Readers can observe a mixture of versions
during publication, and overlapping publishers can leave mixed outputs. An
interrupted collection with a manifest entry and a missing CSV can resume on
the next run.

## Duplicate audit

The audit uses the build's validated inputs and population filter. It runs
the same [SQL](audits/duplicates.sql) on all source records and on the selected
departures before delay calculation or date correction. DuckDB uses an
in-memory connection and prints tables and examples to standard output.

- Exact equality compares all 12 parsed CSV fields, retaining timestamp
  text before conversion and excluding file provenance from the key. CSV
  quoting and line endings are removed by the parser. These counts describe
  equality after parsing and do not measure byte-identical source lines.
- The candidate key uses airline, flight number, origin, destination and the
  parsed scheduled-departure timestamp. Missing timestamps and identifiers
  that are null or empty after trimming spaces are counted separately.
  Distinct timestamp spellings that parse to the same value have a separate
  category when the other fields agree. A missing value and a populated value
  count as different in the conflict checks.
- Each duplicate group contributes its full size to `observations` and its
  size minus one to `excess_observations`. An exact group can occur both within
  a file and across files. The within-file table counts repetitions separately
  for each file.
