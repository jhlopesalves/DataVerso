"""Draw the bilingual departure clock and its hourly lateness strip."""

import json
from pathlib import Path
from textwrap import fill
from typing import cast

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke
from matplotlib.projections.polar import PolarAxes
from numpy.typing import NDArray

import house_style as style
from analysis.hour_effect import BIN_WIDTH_MINUTES, LATE_THRESHOLD_MINUTES
from pipeline.departures import MINUTES_PER_DAY

PT = {
    "title": "O atraso também tem hora",
    "subtitle": (
        "Em {year}, 1 em cada {min_denominator} voos previstos das {min_hour} às "
        "{min_end} decolou com mais de\n"
        "15 min de atraso. Nos previstos das {peak_hour} às {peak_end}, foi quase "
        "1 em cada {peak_denominator}."
    ),
    "early_key": "Adiantado ou até 15 min de atraso",
    "late_key": "Mais de 15 min de atraso",
    "line": "Em cada horário, cerca de 9 em cada 10\n"
    "decolagens ficam dentro da linha preta",
    "panel": "Parcela com mais de 15 min de atraso, por hora prevista",
    "source": "Fonte: ANAC, Voo Regular Ativo (VRA), {year}.",
    "note": (
        "Nota: {departures} voos domésticos regulares realizados, em horário de "
        "Brasília. Cada decolagem é um ponto: o ângulo marca a hora prevista "
        "e a distância ao centro, o atraso, em escala que comprime atrasos longos. "
        "A linha preta é o percentil 90 do atraso a cada 20 min, com intervalo de 95% "
        "por bootstrap de dias. Corrigiram-se prováveis erros de data de dias "
        "inteiros. "
        "Os pontos vão de 30 min de antecipação a 5 h de atraso. "
        "Pontos com leve dispersão aleatória para não se sobreporem. "
        "Nas barras, o intervalo de 95% mais largo tem {widest_interval} p.p."
    ),
    "alt": (
        "Um relógio de 24 horas mostra {departures} decolagens domésticas regulares "
        "em {year}, com o horário previsto de Brasília no ângulo e o atraso na "
        "distância ao centro, em escala não linear que comprime os atrasos longos. "
        "Pontos verde-petróleo indicam decolagens adiantadas ou até 15 minutos "
        "atrasadas, e pontos marrons indicam atrasos maiores. "
        "Pontos com leve dispersão aleatória para não se sobreporem. "
        "A linha preta marca o percentil 90 do atraso a cada 20 minutos, com uma faixa "
        "de 95% por bootstrap de dias. Nas barras por hora prevista, a menor parcela "
        "com mais de 15 minutos de atraso foi de {min_share} das {min_hour} às "
        "{min_end} (1 em cada {min_denominator}), e a maior foi de {peak_share} "
        "das {peak_hour} às {peak_end} (quase 1 em cada {peak_denominator})."
    ),
}
EN = {
    "title": "Delays keep time too",
    "subtitle": (
        "In {year}, 1 in {min_denominator} flights scheduled "
        "{min_hour}\N{EN DASH}{min_end} "
        "left more than 15 min late.\n"
        "For {peak_hour}\N{EN DASH}{peak_end}, it was almost 1 in {peak_denominator}."
    ),
    "early_key": "Early or up to 15 min late",
    "late_key": "More than 15 min late",
    "line": "At each time of day, about 9 in 10\ndepartures fall inside the black line",
    "panel": "Share more than 15 min late, by scheduled hour",
    "source": "Source: ANAC, Voo Regular Ativo (VRA), {year}.",
    "note": (
        "Note: {departures} domestic scheduled flights that departed, in Brasília "
        "time. Each dot is one departure: the angle marks "
        "its scheduled time and the distance from the centre its delay, on a scale "
        "that compresses long delays. The black line is "
        "the 90th percentile of delay per 20 min, with a 95% day-bootstrap interval. "
        "Probable whole-day date errors were corrected. "
        "Dots are capped at 30 min early and 5 h late. "
        "Dots are slightly jittered so they do not overlap. "
        "The widest 95% interval for the bars spans {widest_interval} percentage "
        "points."
    ),
    "alt": (
        "A 24-hour clock plots {departures} domestic scheduled departures in {year}, "
        "with scheduled Brasília time as the angle and delay as distance from "
        "the centre on a nonlinear scale that compresses long delays. Teal dots "
        "mark early departures and those up to 15 minutes late, and brown dots "
        "mark longer delays. Dots are slightly jittered so they do not overlap. "
        "The black line shows the 90th percentile of delay "
        "per 20 minutes, with a 95% day-bootstrap band. The hourly bars show that "
        "{min_share} of flights scheduled "
        "{min_hour}\N{EN DASH}{min_end} left more than 15 "
        "minutes late (1 in {min_denominator}), the lowest share, and "
        "{peak_share} did so at {peak_hour}\N{EN DASH}{peak_end} "
        "(almost 1 in {peak_denominator}), the highest share."
    ),
}

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
STEM = "01_delay_clock"
# Both notes fit the footer in four similarly sized lines at this wrap width.
NOTE_WIDTH = 134

MINUTES_PER_HOUR = 60
RAD_PER_MINUTE = 2 * np.pi / MINUTES_PER_DAY
JITTER_SEED = 2025
EARLY_CLIP, LATE_CLIP = -30, 300
DELAY_SCALE = 12
# Keep the earliest clipped departures a positive distance from the centre.
BASE_RADIUS = 1.85


def _delay_radius(minutes: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map minutes to radius, expanding the region around zero delay."""
    return BASE_RADIUS + np.arcsinh(minutes / DELAY_SCALE)


def main() -> None:
    """Render both PNGs and write their alt text."""
    manifest = json.loads((PROCESSED_DIR / "manifest.json").read_text("utf-8"))
    departures = pd.read_parquet(
        PROCESSED_DIR / "departures.parquet",
        columns=["scheduled_departure", "delay_minutes"],
    )
    hourly = (
        pd.read_parquet(RESULTS_DIR / "share_late_by_hour.parquet")
        .set_index("hour")
        .sort_index()
    )
    bins = pd.read_parquet(RESULTS_DIR / "delay_quantiles_by_bin.parquet")

    scheduled = departures["scheduled_departure"].dt.floor("min").dt
    minutes = (scheduled.hour * MINUTES_PER_HOUR + scheduled.minute).to_numpy(
        dtype=np.int64
    )
    grid_step = np.gcd.reduce(minutes)
    rng = np.random.default_rng(JITTER_SEED)
    time_jitter = rng.uniform(-grid_step / 2, grid_step / 2, len(departures))
    angles = ((minutes + time_jitter) % MINUTES_PER_DAY) * RAD_PER_MINUTE
    rounded = np.rint(departures["delay_minutes"].to_numpy(dtype=np.float64))
    late = departures["delay_minutes"].gt(LATE_THRESHOLD_MINUTES).to_numpy()
    # Spread each rounded delay in the minute ending at it to respect the ring.
    displayed_delays = np.clip(
        rounded - rng.random(len(rounded)), EARLY_CLIP, LATE_CLIP
    )
    radii = _delay_radius(displayed_delays)

    shares = hourly["share_late"]
    minimum = cast(int, shares.idxmin())
    peak = cast(int, shares.idxmax())
    widest_interval = (hourly["bootstrap_upper"] - hourly["bootstrap_lower"]).max()
    hours = shares.index.to_numpy(dtype=np.int64)
    tick_hours = hours[::3]
    hour_angles = tick_hours * MINUTES_PER_HOUR * RAD_PER_MINUTE

    ring_angles = np.linspace(0, 2 * np.pi, 721)
    ring_delays = np.array([0, LATE_THRESHOLD_MINUTES, 60, 240], dtype=np.float64)
    ring_radii = _delay_radius(ring_delays)
    clip_radius = float(_delay_radius(np.array([LATE_CLIP], dtype=np.float64))[0])
    midpoints = bins["bin_start"].to_numpy(dtype=np.float64) + BIN_WIDTH_MINUTES / 2
    profile_angles = (
        np.append(midpoints, midpoints[0] + MINUTES_PER_DAY) * RAD_PER_MINUTE
    )
    profile = bins[["p90_delay_minutes", "p90_bootstrap_lower", "p90_bootstrap_upper"]]
    values = profile.to_numpy(dtype=np.float64).T
    line, lower, upper = _delay_radius(np.column_stack([values, values[:, 0]]))

    style.register_fonts()
    FIGURES_DIR.mkdir(exist_ok=True)
    alt_text = []
    with mpl.rc_context(style.RC_PARAMS):
        for lang, strings, heading in (
            ("pt", PT, "Português (Brasil)"),
            ("en", EN, "English"),
        ):
            time_format = "{hour}h" if lang == "pt" else "{hour:02d}:00"
            hour_labels = [time_format.format(hour=hour) for hour in tick_hours]
            fields = {
                "year": manifest["study_year"],
                "departures": style.format_number(len(departures), lang, 0),
                "min_denominator": round(1 / shares[minimum]),
                "min_hour": time_format.format(hour=minimum),
                "min_end": time_format.format(hour=minimum + 1),
                "min_share": style.format_percent(shares[minimum], lang, 1),
                "peak_denominator": round(1 / shares[peak]),
                "peak_hour": time_format.format(hour=peak),
                "peak_end": time_format.format(hour=peak + 1),
                "peak_share": style.format_percent(shares[peak], lang, 1),
                "widest_interval": style.format_number(100 * widest_interval, lang, 1),
            }
            copy = {key: value.format(**fields) for key, value in strings.items()}
            fig = Figure(figsize=style.SOCIAL_SIZE)
            left, bottom, width, height = style.frame(
                fig,
                title=copy["title"],
                subtitle=copy["subtitle"],
                source=copy["source"],
                note=fill(copy["note"], width=NOTE_WIDTH),
            )
            height_points = 72 * fig.get_figheight()
            fig.legend(
                handles=[
                    Line2D(
                        [],
                        [],
                        color=colour,
                        marker="o",
                        linestyle="none",
                        markersize=5,
                        label=copy[key],
                    )
                    for colour, key in (
                        (style.ACCENT, "early_key"),
                        (style.LATE, "late_key"),
                    )
                ],
                loc="upper left",
                bbox_to_anchor=(left, bottom + height + 12 / height_points),
                borderaxespad=0,
                borderpad=0,
                handlelength=0.5,
                fontsize=style.TICK_SIZE,
                ncols=2,
                frameon=False,
            )

            # Matplotlib centres the square polar axes within the allotted width.
            rect = (
                left,
                bottom + 0.275 * height,
                width,
                0.725 * height - 10 / height_points,
            )
            clock = cast(PolarAxes, fig.add_axes(rect, projection="polar"))
            clock.set_theta_offset(np.pi / 2)
            clock.set_theta_direction(-1)
            clock.set_axis_off()
            clock.set_ylim(0, clip_radius + 0.54)
            for mask, colour, alpha in (
                (~late, style.ACCENT, 0.045),
                (late, style.LATE, 0.16),
            ):
                clock.scatter(
                    angles[mask],
                    radii[mask],
                    s=0.5,
                    alpha=alpha,
                    color=colour,
                    linewidths=0,
                    rasterized=True,
                )

            for radius, label, boundary in zip(
                ring_radii,
                ("0 min", "15 min", "1 h", "4 h"),
                (False, True, False, False),
                strict=True,
            ):
                clock.plot(
                    ring_angles,
                    np.full_like(ring_angles, radius),
                    color=style.SUBTLE if boundary else style.AXIS,
                    linewidth=0.8 if boundary else 0.65,
                    linestyle="--" if boundary else (0, (1, 2.6)),
                    zorder=3,
                )
                clock.annotate(
                    label,
                    (4 * RAD_PER_MINUTE, radius),
                    xytext=(2, -3),
                    textcoords="offset points",
                    ha="left",
                    va="top",
                    color=style.INK if boundary else style.SUBTLE,
                    fontsize=8.5 if boundary else 8,
                    fontweight="semibold" if boundary else "regular",
                    path_effects=[withStroke(linewidth=2, foreground=style.PAPER)],
                    zorder=6,
                )
            hour_label_radius = clip_radius + 0.31
            for angle, label in zip(hour_angles, hour_labels, strict=True):
                clock.text(
                    angle,
                    hour_label_radius,
                    label,
                    ha="center",
                    va="center",
                    color=style.MUTED,
                    fontsize=style.TICK_SIZE,
                )

            clock.fill_between(
                profile_angles, lower, upper, color=style.INK, alpha=0.16, zorder=4
            )
            clock.plot(profile_angles, line, color="black", linewidth=1.05, zorder=5)
            # Resolve the square axes before mapping the 2h label position.
            clock.apply_aspect()
            label_minute = 2 * MINUTES_PER_HOUR
            label_position = clock.transData.transform(
                (label_minute * RAD_PER_MINUTE, hour_label_radius)
            )
            _, label_y = fig.transFigure.inverted().transform(label_position)
            leader_minute = label_minute + 50
            clock.annotate(
                copy["line"],
                (
                    leader_minute * RAD_PER_MINUTE,
                    np.interp(leader_minute, midpoints, line[:-1]),
                ),
                xytext=(left + width, label_y),
                textcoords=fig.transFigure,
                ha="right",
                va="center",
                fontsize=style.TICK_SIZE,
                arrowprops={
                    "arrowstyle": "-",
                    "linewidth": 0.6,
                    "color": style.INK,
                    "connectionstyle": "arc3,rad=0.12",
                    "relpos": (0.0, 0.0),
                    "shrinkB": 0,
                },
                zorder=7,
            )

            strip_height = 0.20 * height
            tick_label_room = 23 / (72 * fig.get_figwidth())
            strip = fig.add_axes(
                (left + tick_label_room, bottom, width - tick_label_room, strip_height)
            )
            fig.text(
                left,
                bottom + strip_height + 5 / height_points,
                copy["panel"],
                fontsize=style.TICK_SIZE,
                fontweight="semibold",
                va="bottom",
            )
            strip.set_axisbelow(True)
            strip.grid(axis="y", color=style.RULE, linewidth=0.6)
            bars = dict(
                zip(
                    hours,
                    strip.bar(hours, shares, width=0.72, color=style.LATE, alpha=0.38),
                    strict=True,
                )
            )
            for hour in (minimum, peak):
                bars[hour].set_alpha(1)
                strip.annotate(
                    style.format_percent(shares[hour], lang, 1),
                    (hour, shares[hour]),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=style.LATE,
                    fontsize=style.TICK_SIZE,
                    fontweight="semibold",
                )
            strip.set_xlim(-0.6, hours[-1] + 0.6)
            strip.set_ylim(0, shares[peak] + 0.044)
            strip.set_xticks(tick_hours, hour_labels)
            strip.set_yticks([0.1, 0.2], ["10%", "20%"])
            strip.tick_params(length=0, labelsize=style.TICK_SIZE, colors=style.MUTED)
            strip.spines[["top", "left", "right"]].set_visible(False)
            strip.spines["bottom"].set_color(style.AXIS)
            strip.spines["bottom"].set_linewidth(0.65)

            fig.savefig(FIGURES_DIR / f"{STEM}_{lang}.png")
            alt_text.append(f"## {heading}\n\n{copy['alt']}\n")

    (FIGURES_DIR / f"{STEM}_alt.md").write_text("\n".join(alt_text), encoding="utf-8")


if __name__ == "__main__":
    main()
