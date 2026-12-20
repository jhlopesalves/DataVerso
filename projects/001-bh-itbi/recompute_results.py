"""Recompute the website statistics from the notebook's calculation cells."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

PROJECT = Path(__file__).resolve().parent
NOTEBOOK = PROJECT / "dataverso_001.ipynb"
CELL_IDS = (
    "471aabdd",  # imports
    "9aa00411",  # constants and source revision
    "b686042d",  # download and type conversion
    "3640ff47",  # residential sample
    "88d9e54f",  # map quantile; stop before requesting tiles
    "8d10c1ab",  # distance gradient
    "9d3ccfab",  # hedonic models
    "5e8b27a4",  # raw geometric mean
    "862480ea",  # round values
)


def calculate(parquet: Path | None = None) -> dict[str, Any]:
    """Run the source cells without opening a kernel, fetching tiles or saving plots."""
    cells = {
        cell["id"]: "".join(cell["source"])
        for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    }
    namespace: dict[str, Any] = {}
    previous = Path.cwd()
    with TemporaryDirectory() as scratch:
        os.chdir(scratch)
        try:
            for cell_id in CELL_IDS:
                code = cells[cell_id]
                if cell_id == "88d9e54f":
                    code, separator, _ = code.partition("# Extent: the data")
                    if not separator:
                        raise ValueError(
                            "Cannot separate map calculations from rendering"
                        )
                exec(compile(code, f"{NOTEBOOK.name}:{cell_id}", "exec"), namespace)
                if cell_id == CELL_IDS[0]:
                    namespace["display"] = lambda *values: None
                    if parquet is not None:
                        namespace["hf_hub_download"] = lambda **kwargs: str(parquet)
        finally:
            os.chdir(previous)

    edge = float(namespace["price_edges"][-2])
    medians = namespace["gradient"].loc[namespace["period_names"][-1], "median"]
    tax = namespace["tax_index"]
    round_bins = namespace["round_bins"].set_index("value")
    return {
        "map": {
            "year": namespace["MAP_YEAR"],
            "upper_quintile_edge": edge,
            "display_threshold": round(edge, -2),
            "sales": len(namespace["map_sales"]),
            "faces": len(namespace["faces"]),
        },
        "distance": {
            "centre_median": float(medians.loc[0.5]),
            "next_band_median": float(medians.loc[1.5]),
            "relative_difference": float(medians.loc[1.5] / medians.loc[0.5] - 1),
        },
        "index": {
            "2022": float(tax.loc[2022, "hedonic"]),
            "2025": float(tax.loc[2025, "hedonic"]),
            "2025_lower": float(tax.loc[2025, "lower"]),
            "2025_upper": float(tax.loc[2025, "upper"]),
            "2025_raw_average": float(tax.loc[2025, "raw_average"]),
        },
        "bunching": {
            "exact_share": float(namespace["exact_share"]),
            "excess_500k": float(round_bins.loc[500_000, "excess"]),
            "factor_1m": float(round_bins.loc[1_000_000, "excess"] + 1),
        },
    }


def main() -> None:
    """Write the unrounded source statistics to the edition's results directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, help="Local copy of the pinned input")
    args = parser.parse_args()
    path = args.parquet.resolve(strict=True) if args.parquet else None
    target = PROJECT / "results" / "figure_statistics.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(
        json.dumps(calculate(path), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
