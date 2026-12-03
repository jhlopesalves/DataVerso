# DataVerso 003 · When do Brazilian flights leave late?

[Notebook](dataverso_003.ipynb) · [DataVerso](../../README.md)

Does the scheduled hour of a domestic flight go with its chance of leaving more than 15 minutes late? This exploration uses ANAC's *Voo Regular Ativo* (VRA) records for 2025, collected directly from ANAC's open-data server: 769,823 regular domestic passenger departures. The figure is in English below; the Portuguese version is in [`figures/`](figures/). The [notebook](dataverso_003.ipynb) walks through every step, from which flights are counted to how robust the result is.

## Findings

### 1. The day starts punctual and ends late

Of the flights scheduled between 05:00 and 06:00, 4.5% left more than 15 minutes late, about 1 in 22. The share rises through the day to 20.0% at 17:00 and peaks at 22.8% between 22:00 and 23:00, almost 1 in 4. The 90th percentile of delay follows the same path: within a few minutes of schedule between 04:00 and 06:00, about half an hour in the evening.

![A 24-hour clock plots 769,823 domestic scheduled departures in 2025, with scheduled Brasília time as the angle and delay as distance from the centre on a nonlinear scale that compresses long delays. Teal dots mark early departures and those up to 15 minutes late, and brown dots mark longer delays. The black line shows the 90th percentile of delay per 20 minutes. Below the clock, 24 bars show the share more than 15 minutes late by scheduled hour, from 4.5% at 05:00 to 22.8% at 22:00.](figures/01_delay_clock_en.png)

### 2. The pattern repeats every month

In every month of 2025 the lowest share falls between 04:00 and 06:00, and the highest is at 22:00 in ten of the twelve months. December is far worse than the rest, with 44% of the flights scheduled at 22:00 leaving late; without December, the year still runs from 4.3% at 05:00 to 20.9% at 22:00.

### 3. The daytime rise persists after adjustment; the 22:00 peak is attenuated

Evening traffic differs from morning traffic in airports, airlines and aircraft rotations. Adjusted for origin airport, airline, month and weekday, the share late still rises from 5.0% at 05:00 to 19.3% at 17:00. The 22:00 peak falls to 20.1%, level with 18:00–20:00, so part of it reflects which flights are scheduled then.

## Methods

- **Population:** Line type `N` (domestic), authorisation code `0` (regular), status `REALIZADO`, scheduled in 2025, using ANAC's code definitions in IAC 1504. Of 1,006,113 source rows, 769,823 remain; the DuckDB audit finds no duplicated departure among them.
- **Clock:** VRA records every airport in Brasília time. Routes flown in both directions have matching scheduled durations, which local times would make differ by one or two hours, and Congonhas departures run from 06:00 to 22:00, its local operating hours.
- **Late:** More than 15 minutes after the scheduled departure, the common departure threshold (CGNA, industry rankings). ANAC's own published percentages use 30 and 60 minutes, and both are checked.
- **Suspected date errors:** A delay almost exactly a whole number of days from zero is corrected when the remainder lies within the 99th percentile of ordinary delays (114 minutes). 388 departures are corrected, 379 of them on four night services, and 75 are kept as recorded.
- **Uncertainty:** Flights on the same day share weather and knock-on delays, so intervals come from a day bootstrap (2,000 replicates of the 365 days). The widest interval for an hourly share spans 2.8 percentage points. Quantiles use NumPy's `inverted_cdf` definition.
- **Adjustment:** A binomial GLM with day-clustered standard errors, standardised over all 2025 departures and fitted with Newton's method, which keeps `analyse.py` within 5 GB of memory.
- **Robustness:** 30- and 60-minute thresholds, recorded delays and the exclusion of corrected rows, origin local time on the same departures, and resampling days within months.

## Limitations

- The data say when departures are late, not why: ANAC's justification code is `N/A` in every 2025 row.
- One year of data: the intervals describe how precisely 2025's days pin down each share, not how the shares change between years.
- Date corrections cannot be verified flight by flight; the hourly shares do not change when they are undone or removed.
- The adjusted shares are model-based (main effects only), and overnight they extrapolate to airports with no departure at that hour.
- The clock's radial scale, $r = r_0 + \operatorname{asinh}(d / 12)$, is a design choice; dots are jittered within their five-minute schedule slot and their recorded minute.
- IAC 1504 dates from 2000, and 2025 uses two authorisation codes it does not define; neither is in the population.

## Reproduce locally

Run from this directory. `collect.py` is needed only when `data/raw/` is empty.

```sh
uv sync --locked --group audit
uv run --locked python collect.py 2025
uv run --locked python build.py
uv run --locked python analyse.py
uv run --locked python figures.py
uv run --locked --group audit python -m audits.duplicates
uv run --locked --group audit pytest
uv run --locked --group audit mypy
uv run --locked ruff format --check .
uv run --locked ruff check .
```

The processed tables and results are committed, so the notebook and the figures run from them directly. `collect.py` reads ANAC's directory listings, so no month or file name is typed by hand, and resumes at file level. `build.py` verifies each raw file against its recorded SHA-256 before reading it.

## Data and provenance

ANAC, *Voo Regular Ativo (VRA)*, the twelve monthly CSV files for 2025 at `https://sistemas.anac.gov.br/dadosabertos/Voos e operações aéreas/Voo Regular Ativo (VRA)/2025/`. The files were generated by ANAC on 28 November 2026 and retrieved on 1 December 2026, between 13:18 and 13:21 UTC; `data/processed/manifest.json` records each file's URL, size, `ETag`, `Last-Modified` and SHA-256.

| File | Contents |
| --- | --- |
| `data/raw/VRA_2025{1..12}.csv` | The twelve monthly VRA files (not committed). |
| `data/raw/retrieval.json` | Source URLs, retrieval metadata and CSV digests (not committed). |
| `data/processed/departures.parquet` | Selected departures with recorded and analysis delays. |
| `data/processed/date_errors.parquet` | Flagged delays, candidate corrections and classifications. |
| `data/processed/manifest.json` | Study year, provenance, population counts and date-error totals. |
| `results/share_late_by_hour.parquet` | Hourly shares over 15 minutes late, with day-bootstrap and Wilson intervals. |
| `results/delay_quantiles_by_bin.parquet` | Median and p90 delays per 20 minutes, with day-bootstrap intervals for p90. |
| `results/adjusted_share_by_hour.parquet` | Raw and standardised hourly shares and their intervals. |
| `results/adjustment_coefficients.parquet` | Logistic model coefficients and day-clustered Wald statistics. |
| `results/robustness_share_by_hour.parquet` | Hourly shares by threshold, date-error treatment and time basis, including the matched time-zone sample. |
| `results/share_late_by_month_hour.parquet` | Departure counts and late shares by month and scheduled hour. |
| `results/analysis_manifest.json` | Analysis settings, model diagnostics, time-zone exclusions and output row counts. |
| `figures/01_delay_clock_pt.png` | Portuguese departure clock and hourly lateness strip. |
| `figures/01_delay_clock_en.png` | English departure clock and hourly lateness strip. |
| `figures/01_delay_clock_alt.md` | Alt text in Portuguese and English. |
