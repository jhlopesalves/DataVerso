"""Draw DataVerso 003's departure clock from the processed and audited tables."""

import hashlib
import json
from math import asinh
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict, cast

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.projections.polar import PolarAxes
from numpy.typing import NDArray

import house_style as style
from pipeline.departures import MINUTES_PER_DAY

PT = {
    "title": "O atraso também tem hora",
    "subtitle": (
        "Entre as {departures} decolagens, a parcela com mais de {threshold} min "
        "de atraso foi de\n"
        "{minimum_share} para as previstas das {minimum_hour} às {minimum_end} e de "
        "{peak_share} das {peak_hour} às {peak_end}."
    ),
    "source": "Fonte: ANAC, Voo Regular Ativo (VRA), {year}.",
    "note": (
        "Nota: Horário de Brasília. Cada ponto é uma decolagem doméstica regular "
        "realizada. Erros de data de um dia inteiro corrigidos.\n"
        "Verde-petróleo marca voos adiantados ou até {threshold} min atrasados. "
        "Em marrom, atrasos maiores e sua parcela por hora nas barras.\n"
        "A linha preta marca o percentil {quantile} por faixa de {bin_width} min. "
        "A faixa sombreada e os intervalos nas barras são de {confidence} "
        "por bootstrap de dias.\n"
        "Os pontos são limitados a {early_clip} min de antecipação e "
        "{late_clip_hours} h de atraso."
    ),
    "alt_heading": "Português (Brasil)",
    "alt": (
        "O relógio de {clock_hours} horas mostra {departures} decolagens domésticas "
        "regulares dos arquivos da ANAC de {year}, dispostas pelo horário de partida "
        "previsto, no fuso de Brasília. A distância ao centro cresce com o atraso, "
        "e os pontos marrons marcam partidas mais de {threshold} minutos depois "
        "do previsto. As barras externas mostram a parcela em atraso por hora, de "
        "{minimum_share} entre {minimum_hour} e {minimum_end}, o mínimo do dia, a "
        "{peak_share} entre {peak_hour} e {peak_end}, o pico da noite. A linha preta "
        "mostra o percentil {quantile} do atraso por faixa de {bin_width} minutos, "
        "e tanto a linha quanto as barras têm intervalos de {confidence} "
        "por bootstrap de dias."
    ),
    "hour_tick": "{hour}h",
    "minute_ring": "{delay} min",
    "hour_ring": "{delay} h",
}
EN = {
    "title": "Delays keep time too",
    "subtitle": (
        "Of {departures} departures, the share more than {threshold} min late was\n"
        "{minimum_share} for flights scheduled {minimum_hour}\N{EN DASH}{minimum_end} "
        "and {peak_share} at {peak_hour}\N{EN DASH}{peak_end}."
    ),
    "source": "Source: ANAC, Voo Regular Ativo (VRA), {year}.",
    "note": (
        "Note: Brasília time. Each dot is a domestic scheduled flight that departed. "
        "Whole-day date errors were corrected.\n"
        "Teal marks early departures or those up to {threshold} min late. Brown marks "
        "longer delays. The bars show the share late by hour.\n"
        "The black line marks the {quantile}th percentile per {bin_width}-min bin. "
        "The shaded band and bar whiskers show {confidence} day-bootstrap intervals.\n"
        "Departures more than {early_clip} min early or {late_clip_hours} h late "
        "are plotted at those limits."
    ),
    "alt_heading": "English",
    "alt": (
        "A {clock_hours}-hour clock plots {departures} domestic scheduled departures "
        "from ANAC's {year} files by scheduled departure time in the Brasília time "
        "zone. Distance from the centre increases with delay, and brown dots mark "
        "flights that departed more than {threshold} minutes late. "
        "The outer bars show the share late by scheduled hour, from a daily low of "
        "{minimum_share} at {minimum_hour}\N{EN DASH}{minimum_end} to an evening "
        "peak of {peak_share} at {peak_hour}\N{EN DASH}{peak_end}. "
        "The black line shows the {quantile}th percentile of delay per "
        "{bin_width}-minute bin, and both the line and bars show {confidence} "
        "day-bootstrap intervals."
    ),
    "hour_tick": "{hour}h",
    "minute_ring": "{delay} min",
    "hour_ring": "{delay} h",
}
LANGUAGES = {"pt": PT, "en": EN}

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
STEM = "01_delay_clock"

MINUTES_PER_HOUR = 60
RAD_PER_MINUTE = 2 * np.pi / MINUTES_PER_DAY
HOUR_ANGLE = MINUTES_PER_HOUR * RAD_PER_MINUTE
EVENING_START_HOUR = 18
JITTER_SEED = 2025
JITTER_MINUTES = 0.5
EARLY_CLIP, LATE_CLIP = -30, 300
DELAY_SCALE = 12
# At -30 min the radius is about 0.20, leaving room for jitter near the centre.
R0 = 1.85
BAR_BASE = R0 + asinh((LATE_CLIP + JITTER_MINUTES) / DELAY_SCALE) + 0.14
BAR_SCALE = 7.0

type Floats = NDArray[np.float64]


class AnalysisConstants(TypedDict):
    """Figure settings recorded by the audited analysis."""

    late_threshold_minutes: int
    bin_width_minutes: int
    confidence_level: float
    upper_delay_quantile: float


def _clock_time(hour: int, lang: str) -> str:
    """Format an hour boundary in the language of the running text."""
    return f"{hour}h" if lang == "pt" else f"{hour:02d}:00"


def _make_copy(
    lang: str,
    hourly: pd.DataFrame,
    year: int,
    constants: AnalysisConstants,
    minimum: int,
    peak: int,
) -> dict[str, str]:
    """Substitute the audited headline statistics and figure settings."""
    shares = hourly["share_late"].to_numpy(dtype=np.float64)
    fields = {
        "departures": style.format_number(hourly["departures"].sum(), lang, 0),
        "year": str(year),
        "threshold": style.format_number(constants["late_threshold_minutes"], lang, 0),
        "quantile": style.format_number(
            100 * constants["upper_delay_quantile"], lang, 0
        ),
        "bin_width": style.format_number(constants["bin_width_minutes"], lang, 0),
        "confidence": style.format_percent(constants["confidence_level"], lang, 0),
        "early_clip": style.format_number(-EARLY_CLIP, lang, 0),
        "late_clip_hours": style.format_number(LATE_CLIP / MINUTES_PER_HOUR, lang, 0),
        "clock_hours": style.format_number(len(hourly), lang, 0),
        "minimum_hour": _clock_time(minimum, lang),
        "minimum_end": _clock_time(minimum + 1, lang),
        "minimum_share": style.format_percent(shares[minimum], lang, 1),
        "peak_hour": _clock_time(peak, lang),
        "peak_end": _clock_time(peak + 1, lang),
        "peak_share": style.format_percent(shares[peak], lang, 1),
    }
    return {
        key: LANGUAGES[lang][key].format(**fields)
        for key in ("title", "subtitle", "source", "note", "alt_heading", "alt")
    }


def _delay_radius(minutes: Floats) -> Floats:
    """Map minutes to radius, expanding the region around zero delay."""
    return R0 + np.arcsinh(minutes / DELAY_SCALE)


def _dot_positions(departures: pd.DataFrame) -> tuple[Floats, Floats]:
    """Return jittered angles and radii in the order of the departure table."""
    scheduled = departures["scheduled_departure"]
    minutes = (scheduled - scheduled.dt.normalize()).dt.total_seconds().to_numpy(
        dtype=np.float64
    ) / MINUTES_PER_HOUR
    delay = departures["delay_minutes"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(JITTER_SEED)
    time_jitter, delay_jitter = rng.uniform(
        -JITTER_MINUTES, JITTER_MINUTES, (2, len(departures))
    )
    angles = ((minutes + time_jitter) % MINUTES_PER_DAY) * RAD_PER_MINUTE
    # Clip first, so values at the two display limits still get spread by jitter.
    radii = _delay_radius(np.clip(delay, EARLY_CLIP, LATE_CLIP) + delay_jitter)
    return angles, radii


def _draw_delay_rings(ax: PolarAxes, lang: str, threshold: int) -> None:
    """Draw the four delay guides and label them in the sparse overnight sector."""
    circle = np.linspace(0, 2 * np.pi, 721)
    # Use the sector just before midnight, where the curve clears the 15-min label.
    label_angle = (MINUTES_PER_DAY - 33) * RAD_PER_MINUTE
    minutes = np.array([0, threshold, MINUTES_PER_HOUR, 4 * MINUTES_PER_HOUR])
    for delay, radius in zip(minutes, _delay_radius(minutes), strict=True):
        highlighted = delay == threshold
        ax.plot(
            circle,
            np.full_like(circle, radius),
            color=style.SUBTLE if highlighted else style.AXIS,
            linewidth=0.95 if highlighted else 0.65,
            linestyle=(0, (1, 2.6)),
            zorder=3,
        )
        if delay >= MINUTES_PER_HOUR:
            key, value = "hour_ring", delay / MINUTES_PER_HOUR
        else:
            key, value = "minute_ring", float(delay)
        ax.text(
            label_angle,
            radius,
            LANGUAGES[lang][key].format(delay=style.format_number(value, lang, 0)),
            ha="center",
            va="center",
            fontsize=style.LABEL_SIZE,
            fontweight="semibold" if highlighted else "medium",
            color=style.INK,
            bbox={"facecolor": style.PAPER, "edgecolor": "none", "pad": 1.4},
            zorder=6,
        )


def _draw_quantiles(ax: PolarAxes, bins: pd.DataFrame, bin_width: int) -> None:
    """Connect the bin midpoints around the full clock, including across midnight."""
    midpoints = bins["bin_start"].to_numpy(dtype=np.float64) + bin_width / 2
    theta = np.append(midpoints, midpoints[0] + MINUTES_PER_DAY) * RAD_PER_MINUTE
    columns = ("p90_delay_minutes", "p90_bootstrap_lower", "p90_bootstrap_upper")
    radii = []
    for column in columns:
        values = bins[column].to_numpy(dtype=np.float64)
        radii.append(_delay_radius(np.append(values, values[0])))
    line, lower, upper = radii
    ax.fill_between(theta, lower, upper, color=style.INK, alpha=0.16, zorder=4)
    ax.plot(theta, line, color="black", linewidth=1.05, zorder=5)


def _draw_hourly_bars(
    ax: PolarAxes, hourly: pd.DataFrame, lang: str, minimum: int, peak: int
) -> None:
    """Place shares and pointwise bootstrap whiskers outside the flight cloud."""
    hours = hourly.index.to_numpy(dtype=np.float64)
    centres = (hours + 0.5) * HOUR_ANGLE
    shares = hourly["share_late"].to_numpy(dtype=np.float64)
    lower = BAR_BASE + BAR_SCALE * hourly["bootstrap_lower"].to_numpy(dtype=np.float64)
    upper = BAR_BASE + BAR_SCALE * hourly["bootstrap_upper"].to_numpy(dtype=np.float64)
    bars = ax.bar(
        centres,
        BAR_SCALE * shares,
        width=0.80 * HOUR_ANGLE,
        bottom=BAR_BASE,
        color=style.LATE,
        linewidth=0,
        alpha=0.78,
    )
    cap = 0.07 * HOUR_ANGLE
    ax.vlines(centres, lower, upper, colors=style.INK, linewidths=0.70, zorder=3)
    for ends in (lower, upper):
        ax.hlines(
            ends,
            centres - cap,
            centres + cap,
            colors=style.INK,
            linewidths=0.70,
            zorder=3,
        )

    for hour in (minimum, peak):
        bars.patches[hour].set_alpha(1)
        theta = centres[hour]
        # Anchor on the rim-facing side to keep even a short bar's label clear.
        horizontal = np.sin(theta)
        vertical = np.cos(theta)
        ax.text(
            theta,
            upper[hour] + 0.30,
            style.format_percent(shares[hour], lang, 1),
            ha="left"
            if horizontal > 0.5
            else "right"
            if horizontal < -0.5
            else "center",
            va="bottom" if vertical > 0.5 else "top" if vertical < -0.5 else "center",
            fontsize=11.0,
            fontweight="semibold",
            color=style.LATE,
        )

    tick_radius = float(np.nanmax(upper)) + 0.72
    for hour in range(0, len(hours), 3):
        tick = LANGUAGES[lang]["hour_tick"].format(
            hour=style.format_number(hour, lang, 0)
        )
        ax.text(
            hour * HOUR_ANGLE,
            tick_radius,
            tick,
            ha="center",
            va="center",
            fontsize=style.TICK_SIZE,
            color=style.MUTED,
        )
    ax.set_ylim(0, tick_radius + 0.34)


def main() -> None:
    """Read the audited inputs and publish both PNGs and their shared alt text."""
    manifest = json.loads((RESULTS_DIR / "analysis_manifest.json").read_text("utf-8"))
    constants = cast(AnalysisConstants, manifest["constants"])
    processed = json.loads((PROCESSED_DIR / "manifest.json").read_text("utf-8"))
    # Monthly VRA names start with the release year, even for a flight scheduled
    # in the following calendar year. Cite the year of the actual source files.
    (year,) = {int(name.removeprefix("VRA_")[:4]) for name in processed["source_files"]}
    path = PROCESSED_DIR / "departures.parquet"
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != manifest["inputs"]["data/processed/departures.parquet"]["sha256"]:
            raise ValueError("Departures differ from the input recorded by analyse.py.")
        source.seek(0)
        departures = pd.read_parquet(
            source, columns=["scheduled_departure", "delay_minutes"]
        )

    hourly = (
        pd.read_parquet(RESULTS_DIR / "share_late_by_hour.parquet")
        .set_index("hour")
        .sort_index()
    )
    bins = pd.read_parquet(RESULTS_DIR / "delay_quantiles_by_bin.parquet").sort_values(
        "bin_start"
    )
    if (
        len(departures) != hourly["departures"].sum()
        or len(departures) != bins["departures"].sum()
    ):
        raise ValueError(
            "Departure counts differ between the processed and analysis tables."
        )

    if not hourly.index.equals(pd.RangeIndex(MINUTES_PER_DAY // MINUTES_PER_HOUR)):
        raise ValueError("Expected one row for each scheduled hour.")
    shares = hourly["share_late"].to_numpy(dtype=np.float64)
    minimum = int(np.nanargmin(shares))
    peak = EVENING_START_HOUR + int(np.nanargmax(shares[EVENING_START_HOUR:]))
    threshold = constants["late_threshold_minutes"]
    angles, radii = _dot_positions(departures)
    # Colour follows the audited delay before clipping or jitter.
    late = departures["delay_minutes"].gt(threshold).to_numpy(dtype=bool)
    style.register_fonts()
    FIGURES_DIR.mkdir(exist_ok=True)
    alt_text = []
    with (
        mpl.rc_context(style.RC_PARAMS),
        TemporaryDirectory(dir=FIGURES_DIR) as staging,
    ):
        for lang in LANGUAGES:
            copy = _make_copy(lang, hourly, year, constants, minimum, peak)
            fig = Figure(figsize=style.SOCIAL_SIZE)
            FigureCanvasAgg(fig)
            rect = style.frame(
                fig,
                title=copy["title"],
                subtitle=copy["subtitle"],
                source=copy["source"],
                note=copy["note"],
            )
            ax = PolarAxes(fig, rect, theta_offset=np.pi / 2, theta_direction=-1)
            fig.add_axes(ax)
            ax.set_axis_off()
            for mask, colour in ((~late, style.ACCENT), (late, style.LATE)):
                ax.scatter(
                    angles[mask],
                    radii[mask],
                    s=0.52,
                    alpha=0.075,
                    color=colour,
                    linewidths=0,
                    rasterized=True,
                )
            _draw_delay_rings(ax, lang, threshold)
            _draw_quantiles(ax, bins, constants["bin_width_minutes"])
            _draw_hourly_bars(ax, hourly, lang, minimum, peak)
            fig.savefig(Path(staging) / f"{STEM}_{lang}.png")
            fig.clear()
            alt_text.append(f"## {copy['alt_heading']}\n\n{copy['alt']}\n")

        (Path(staging) / f"{STEM}_alt.md").write_text(
            "\n".join(alt_text), encoding="utf-8"
        )
        for staged in sorted(Path(staging).iterdir()):
            staged.replace(FIGURES_DIR / staged.name)


if __name__ == "__main__":
    main()
