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

## Analysis

Run the analysis from this project directory after building the two processed
Parquet tables.

```sh
uv run --locked python analyse.py
```

The analysis uses all built departures. Scheduled times are in Brasília time
unless a variant specifies origin local time. A flight is late if it departs
strictly more than 15 minutes after schedule. Shares are proportions from 0
to 1, and delay quantiles are in minutes.

| File in `results/` | Contents |
| --- | --- |
| `share_late_by_hour.parquet` | Departure counts, late counts and shares for the 24 scheduled hours, with 95% day-bootstrap and Wilson intervals. |
| `delay_quantiles_by_bin.parquet` | Departure counts, median and 90th-percentile delays, and a 95% day-bootstrap interval for the 90th percentile. `bin_start` is the number of minutes after midnight at the start of each 20-minute bin. |
| `adjusted_share_by_hour.parquet` | Raw and standardised shares by hour with pointwise 95% intervals. |
| `robustness_share_by_hour.parquet` | Hourly point estimates and counts for the 15-, 30- and 60-minute thresholds, alternative treatments of corrected dates and origin local time. |
| `share_late_by_month_hour.parquet` | Departure counts, late counts and shares for each scheduled calendar month and hour. |
| `analysis_manifest.json` | Input SHA-256 digests, constants, row counts, model and pooling details, airports excluded from the origin-local variant and package versions. |

Flights scheduled on the same calendar day can share weather, congestion
and disruptions. Each of the 2,000 bootstrap replicates draws whole scheduled
dates with replacement, retaining every departure on each sampled date.
Wilson intervals are included as an independence-based comparison.

The binomial GLM uses categorical hour, origin, airline, month and weekday,
with covariance clustered by scheduled date. If an origin has only one
outcome, the model pools all origins up to the size of the largest such
group to address separation. The standardised share for each hour averages
the predictions for all departures with the hour set to that value.
The adjusted intervals use 1,000 draws from the fitted coefficients' joint
normal approximation with the clustered covariance.

The recorded-delay variant restores the audit values from
`date_errors.parquet` for corrected departures. The origin-local variant
converts scheduled timestamps using the ICAO time zones from `airportsdata`
and omits departures whose origin has no time zone in that lookup.

## Figures

After building and running the analysis, render the delay clock from this
project directory.

```sh
uv run --locked python figures.py
```

The command writes the [Portuguese](figures/01_delay_clock_pt.png) and
[English](figures/01_delay_clock_en.png) portraits and their
[alt text](figures/01_delay_clock_alt.md). Each dot uses the departure's
scheduled Brasília time and corrected delay. Clipping and jitter affect the
dot positions only. The outer bars and black line use the saved hourly
shares and 20-minute delay quantiles with pointwise day-bootstrap intervals.
