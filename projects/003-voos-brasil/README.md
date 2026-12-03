# DataVerso 003 — Flight departures in Brazil

This project uses ANAC's Voo Regular Ativo (VRA) data to describe departure delays by scheduled time for domestic regular passenger flights in Brazil in 2025.

## Reproduce

Run from this directory. Use the collection command if the raw files are missing.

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

## Outputs

| File | Contents |
| --- | --- |
| `data/raw/VRA_20251.csv` | January 2025 VRA records. |
| `data/raw/VRA_20252.csv` | February 2025 VRA records. |
| `data/raw/VRA_20253.csv` | March 2025 VRA records. |
| `data/raw/VRA_20254.csv` | April 2025 VRA records. |
| `data/raw/VRA_20255.csv` | May 2025 VRA records. |
| `data/raw/VRA_20256.csv` | June 2025 VRA records. |
| `data/raw/VRA_20257.csv` | July 2025 VRA records. |
| `data/raw/VRA_20258.csv` | August 2025 VRA records. |
| `data/raw/VRA_20259.csv` | September 2025 VRA records. |
| `data/raw/VRA_202510.csv` | October 2025 VRA records. |
| `data/raw/VRA_202511.csv` | November 2025 VRA records. |
| `data/raw/VRA_202512.csv` | December 2025 VRA records. |
| `data/raw/retrieval.json` | Source URLs, retrieval metadata and CSV digests. |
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
