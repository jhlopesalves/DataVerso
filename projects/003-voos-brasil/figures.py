"""Draw the bilingual departure clock, volume ring, and hourly lateness strip."""

import json
import sys
from pathlib import Path
from textwrap import fill
from typing import cast

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.projections.polar import PolarAxes
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray

import house_style as style
from analysis.hour_effect import BIN_WIDTH_MINUTES, LATE_THRESHOLD_MINUTES
from pipeline.departures import MINUTES_PER_DAY

PT = {
    "title": "A chance de atraso cresce ao longo do dia",
    "subtitle": (
        "Voos domésticos no Brasil, {year}: a proporção que partiu com mais de 15 "
        "minutos de atraso variou de {min_share}, entre {min_hour} e {min_end}, a "
        "{peak_share}, entre {peak_hour} e {peak_end}."
    ),
    "line_key": "9 em cada 10 voos ficam\ndentro da linha preta",
    "delay_title": "Atraso (distância ao centro)",
    "on_time": "no horário",
    "or_more": "ou mais",
    "ring_title": "Barras no contorno",
    "ring_subtitle": "voos por hora",
    "thousands": "{thousands} mil",
    "panel": "Percentual com mais de 15 min de atraso, por hora prevista",
    "panel_note": "Faixas: intervalos de confiança de 95% (métodos na nota)",
    "observed": "observado",
    "adjusted": "ajustado",
    "source": "Fonte: ANAC, Voo Regular Ativo (VRA), {year}.",
    "note": (
        "Nota: {departures} voos domésticos regulares realizados, em horário de "
        "Brasília. Cada voo é um ponto: o ângulo marca a hora prevista de partida e a "
        "distância ao centro, o atraso na partida, em escala que comprime atrasos "
        "longos; a régua à esquerda reproduz essa escala. Pontos atrasados foram "
        "desenhados mais opacos para destacar a cauda. Pontos limitados a 30 min de "
        "antecipação e 5 h de atraso, com leve dispersão aleatória. Intervalos de "
        "95%: bootstrap de dias para o observado; simulação a partir da covariância "
        "agrupada por dia para o ajustado. Prováveis erros de data em dias inteiros "
        "foram corrigidos. Ajustado: regressão logística com aeroporto de origem, "
        "companhia aérea, mês e dia da semana."
    ),
    "alt": (
        "Um relógio de 24 horas mostra {departures} voos domésticos regulares "
        "realizados em {year}, com a hora prevista de partida (horário de Brasília) no "
        "ângulo e o atraso na partida na distância ao centro, em escala não linear que "
        "comprime atrasos longos. Os pontos têm quatro cores por faixa de atraso: "
        "verde-petróleo escuro para voos adiantados ou no horário, verde-petróleo para "
        "atrasos de até {late_threshold} minutos, laranja escuro de {late_threshold} a "
        "60 minutos e laranja claro acima de 60 minutos. Um anel sólido marca partidas "
        "no horário (0 minuto), e uma linha preta mostra o percentil 90 do atraso a "
        "cada {bin_width} minutos (de {p90_min} a {p90_max} minutos), com faixa de "
        "confiança de 95% por bootstrap de dias. No contorno externo, barras "
        "empilhadas pelas mesmas quatro faixas mostram o volume de voos por hora "
        "prevista, de {quietest_departures} entre {quietest_hour} e {quietest_end} a "
        "{busiest_departures} entre {busiest_hour} e {busiest_end}, destacando os "
        "extremos de atraso acima de {late_threshold} minutos: {min_share} entre "
        "{min_hour} e {min_end} e {peak_share} entre {peak_hour} e {peak_end}. No "
        "painel inferior, a curva observada (com intervalo de 95% por bootstrap de "
        "dias) e a curva tracejada ajustada por aeroporto de origem, companhia aérea, "
        "mês e dia da semana (com intervalo de 95% simulado da covariância agrupada "
        "por dia) sobem juntas ao longo do dia: a ajustada vai de "
        "{adjusted_min_share} entre {min_hour} e {min_end} ao pico de "
        "{adjusted_peak_share} entre {adjusted_peak_hour} e {adjusted_peak_end}, "
        "ficando em {adjusted_at_peak} entre {peak_hour} e {peak_end}."
    ),
}
EN = {
    "title": "The chance of a delay rises through the day",
    "subtitle": (
        "Domestic flights in Brazil, {year}: the share that departed more than 15 "
        "minutes late ranged from {min_share} ({min_hour}\N{EN DASH}{min_end}) to "
        "{peak_share} ({peak_hour}\N{EN DASH}{peak_end})."
    ),
    "line_key": "9 in 10 flights fall\ninside the black line",
    "delay_title": "Delay (distance from centre)",
    "on_time": "on time",
    "or_more": "or more",
    "ring_title": "Outer bars",
    "ring_subtitle": "flights per hour",
    "thousands": "{thousands}k",
    "panel": "Share more than 15 min late, by scheduled hour",
    "panel_note": "Bands: 95% confidence intervals (methods in the note)",
    "observed": "observed",
    "adjusted": "adjusted",
    "source": "Source: ANAC, Voo Regular Ativo (VRA), {year}.",
    "note": (
        "Note: {departures} domestic scheduled flights that departed, in Brasília "
        "time. Each dot is one flight: the angle marks its scheduled departure time "
        "and the distance from the centre its departure delay, on a scale that "
        "compresses long delays; the ruler on the left reproduces that scale. Late "
        "dots are drawn more opaque to show the tail. Dots are capped at 30 min early "
        "and 5 h late, and slightly jittered. 95% intervals: day bootstrap for the "
        "observed share; simulation from the day-clustered covariance for the "
        "adjusted share. Probable whole-day date errors were corrected. Adjusted: "
        "logistic regression on origin airport, airline, month and weekday."
    ),
    "alt": (
        "A 24-hour clock plots {departures} domestic scheduled flights that departed "
        "in {year}, with scheduled departure time (Brasília time) as the angle and "
        "departure delay as distance from the centre on a nonlinear scale that "
        "compresses long delays. Dots are coloured in four delay bands: dark teal for "
        "early or on-time departures, teal for delays up to {late_threshold} minutes, "
        "dark orange for {late_threshold} to 60 minutes, and light orange for over "
        "60 minutes. A solid ring marks on-time departures (0 minutes), and a black "
        "line traces the 90th percentile of delay per {bin_width}-minute bin (from "
        "{p90_min} to {p90_max} minutes) with a 95% day-bootstrap band. Around the "
        "rim, stacked bars in the same four bands show flights per scheduled hour, "
        "from {quietest_departures} at {quietest_hour}\N{EN DASH}{quietest_end} to "
        "{busiest_departures} at {busiest_hour}\N{EN DASH}{busiest_end}, with labels "
        "at the lowest and highest shares over {late_threshold} minutes late: "
        "{min_share} ({min_hour}\N{EN DASH}{min_end}) and {peak_share} "
        "({peak_hour}\N{EN DASH}{peak_end}). Below, a line chart compares the "
        "observed late share (with a 95% day-bootstrap band) and the dashed share "
        "adjusted for origin airport, airline, month and weekday (with a 95% band "
        "simulated from the day-clustered covariance): the adjusted series rises from "
        "{adjusted_min_share} ({min_hour}\N{EN DASH}{min_end}) to a peak of "
        "{adjusted_peak_share} ({adjusted_peak_hour}\N{EN DASH}{adjusted_peak_end}), "
        "and stands at {adjusted_at_peak} in the "
        "{peak_hour}\N{EN DASH}{peak_end} observed peak hour."
    ),
}

PROJECT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"
WEB_DIR = PROJECT_DIR / "web"
STEM = "01_delay_clock"
SUBTITLE_WIDTH = 84
# Portuguese runs 50 characters longer than English; per-language widths give both
# notes six balanced lines and match the footer height across both figures.
NOTE_WIDTH = {"pt": 119, "en": 111}

MINUTES_PER_HOUR = 60
RAD_PER_MINUTE = 2 * np.pi / MINUTES_PER_DAY
JITTER_SEED = 2025
EARLY_CLIP, LATE_CLIP = -30, 300
DELAY_SCALE = 12
# Keep the earliest clipped departures a positive distance from the centre.
BASE_RADIUS = 1.85
ZERO_RING_COLOUR = "#3d3b38"

# Upper edges of the first three delay bands in minutes; the fourth is open.
BAND_EDGES = (0, LATE_THRESHOLD_MINUTES, MINUTES_PER_HOUR)
BAND_COLOURS = (
    style.ON_TIME,
    style.WITHIN_THRESHOLD,
    style.MODERATE_LATE,
    style.SEVERE_LATE,
)
# Dots: the two on-time bands are dense, the two late bands sparse.
DOT_ALPHAS = (0.045, 0.045, 0.16, 0.16)
# Teal steps back in the volume ring so the late caps stand out.
RING_ALPHAS = (0.75, 0.75, 1.0, 1.0)
RING_GAP, RING_LENGTH = 0.2, 2.3


def _delay_radius(minutes: NDArray[np.float64]) -> NDArray[np.float64]:
    """Map minutes to radius, expanding the region around zero delay."""
    return BASE_RADIUS + np.arcsinh(minutes / DELAY_SCALE)


def main(*, web: bool = False) -> None:
    """Render both PNGs and write their alt text.

    With ``web=True`` the plot is drawn without its frame and saved as an SVG in
    ``web/``, and ``web/figures.json`` records its title, subtitle, source and alt
    text in both languages; the PNGs and the alt-text file are left alone.
    """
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
    adjusted = (
        pd.read_parquet(RESULTS_DIR / "adjusted_share_by_hour.parquet")
        .set_index("hour")
        .sort_index()
    )
    bins = pd.read_parquet(RESULTS_DIR / "delay_quantiles_by_bin.parquet")

    delays = departures["delay_minutes"].to_numpy(dtype=np.float64)
    # Classify using recorded delays before rounding and jittering for display.
    band = np.searchsorted(BAND_EDGES, delays, side="left")
    scheduled = departures["scheduled_departure"].dt.floor("min").dt
    minutes = (scheduled.hour * MINUTES_PER_HOUR + scheduled.minute).to_numpy(
        dtype=np.int64
    )
    grid_step = np.gcd.reduce(minutes)
    rng = np.random.default_rng(JITTER_SEED)
    time_jitter = rng.uniform(-grid_step / 2, grid_step / 2, len(departures))
    angles = ((minutes + time_jitter) % MINUTES_PER_DAY) * RAD_PER_MINUTE
    rounded = np.rint(delays)
    # Spread each rounded delay in the minute ending at it to respect the zero ring.
    displayed_delays = np.clip(
        rounded - rng.random(len(rounded)), EARLY_CLIP, LATE_CLIP
    )
    radii = _delay_radius(displayed_delays)

    shares = hourly["share_late"]
    bootstrap_lower = hourly["bootstrap_lower"]
    bootstrap_upper = hourly["bootstrap_upper"]
    adjusted_shares = adjusted["adjusted_share_late"]
    adjusted_lower = adjusted["adjusted_lower"]
    adjusted_upper = adjusted["adjusted_upper"]

    minimum = cast(int, shares.idxmin())
    peak = cast(int, shares.idxmax())
    adjusted_peak = cast(int, adjusted_shares.idxmax())
    hours = shares.index.to_numpy(dtype=np.int64)
    band_counts = pd.crosstab(departures["scheduled_departure"].dt.hour, band).reindex(
        index=hours, columns=range(len(BAND_COLOURS)), fill_value=0
    )
    band_fractions = band_counts.sum(axis=0).to_numpy(dtype=np.float64) / len(
        departures
    )
    hourly_totals = hourly["departures"]
    quietest = cast(int, hourly_totals.idxmin())
    busiest = cast(int, hourly_totals.idxmax())
    max_hourly = int(hourly_totals.loc[busiest])
    ring_scale = RING_LENGTH / max_hourly
    ring_ticks = np.asarray(
        MaxNLocator(nbins=3, prune="upper").tick_values(0, max_hourly), dtype=np.int64
    )

    tick_hours = hours[::3]
    hour_angles = tick_hours * MINUTES_PER_HOUR * RAD_PER_MINUTE
    bar_angles = (hours + 0.5) * MINUTES_PER_HOUR * RAD_PER_MINUTE
    bar_width = 0.7 * MINUTES_PER_HOUR * RAD_PER_MINUTE

    ring_angles = np.linspace(0, 2 * np.pi, 721)
    edges = (EARLY_CLIP, *BAND_EDGES, LATE_CLIP)
    edge_radii = _delay_radius(np.array(edges, dtype=np.float64))
    clip_radius = float(edge_radii[-1])
    ring_base = clip_radius + RING_GAP
    hour_label_radius = ring_base + RING_LENGTH + 0.45

    midpoints = bins["bin_start"].to_numpy(dtype=np.float64) + BIN_WIDTH_MINUTES / 2
    profile_angles = (
        np.append(midpoints, midpoints[0] + MINUTES_PER_DAY) * RAD_PER_MINUTE
    )
    profile = bins[["p90_delay_minutes", "p90_bootstrap_lower", "p90_bootstrap_upper"]]
    values = profile.to_numpy(dtype=np.float64).T
    line, lower, upper = _delay_radius(np.column_stack([values, values[:, 0]]))

    style.register_fonts()
    FIGURES_DIR.mkdir(exist_ok=True)
    WEB_DIR.mkdir(exist_ok=True)
    alt_text = []
    record: dict[str, dict[str, str]] = {
        "title": {},
        "subtitle": {},
        "source": {},
        "alt": {},
    }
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
                "late_threshold": LATE_THRESHOLD_MINUTES,
                "bin_width": BIN_WIDTH_MINUTES,
                "min_hour": time_format.format(hour=minimum),
                "min_end": time_format.format(hour=minimum + 1),
                "min_share": style.format_percent(float(shares.loc[minimum]), lang, 1),
                "peak_hour": time_format.format(hour=peak),
                "peak_end": time_format.format(hour=peak + 1),
                "peak_share": style.format_percent(float(shares.loc[peak]), lang, 1),
                "p90_min": style.format_number(
                    float(bins["p90_delay_minutes"].min()), lang, 0
                ),
                "p90_max": style.format_number(
                    float(bins["p90_delay_minutes"].max()), lang, 0
                ),
                "quietest_departures": style.format_number(
                    int(hourly_totals.loc[quietest]), lang, 0
                ),
                "quietest_hour": time_format.format(hour=quietest),
                "quietest_end": time_format.format(hour=quietest + 1),
                "busiest_departures": style.format_number(max_hourly, lang, 0),
                "busiest_hour": time_format.format(hour=busiest),
                "busiest_end": time_format.format(hour=busiest + 1),
                "adjusted_min_share": style.format_percent(
                    float(adjusted_shares.loc[minimum]), lang, 1
                ),
                "adjusted_peak_hour": time_format.format(hour=adjusted_peak),
                "adjusted_peak_end": time_format.format(hour=adjusted_peak + 1),
                "adjusted_peak_share": style.format_percent(
                    float(adjusted_shares.loc[adjusted_peak]), lang, 1
                ),
                "adjusted_at_peak": style.format_percent(
                    float(adjusted_shares.loc[peak]), lang, 1
                ),
                "thousands": "{thousands}",
            }
            copy = {key: value.format(**fields) for key, value in strings.items()}
            fig = Figure(figsize=style.SOCIAL_SIZE)
            left, bottom, width, height = style.frame(
                fig,
                title=copy["title"],
                subtitle=fill(copy["subtitle"], width=SUBTITLE_WIDTH),
                source=copy["source"],
                note=fill(copy["note"], width=NOTE_WIDTH[lang]),
                draw=not web,
            )
            height_points = 72 * fig.get_figheight()
            px_per_point = fig.dpi / 72

            panel_height = 0.19 * height
            key_column = 0.18 * width
            # Shift the polar axes right to clear the key column while keeping height.
            rect = (
                left + key_column,
                bottom + 0.295 * height,
                width - key_column,
                0.705 * height,
            )
            clock = cast(PolarAxes, fig.add_axes(rect, projection="polar"))
            clock.set_theta_offset(np.pi / 2)
            clock.set_theta_direction(-1)
            clock.set_axis_off()
            clock.set_ylim(0, hour_label_radius + 0.2)

            for index, (colour, alpha) in enumerate(
                zip(BAND_COLOURS, DOT_ALPHAS, strict=True)
            ):
                mask = band == index
                clock.scatter(
                    angles[mask],
                    radii[mask],
                    s=0.5,
                    alpha=alpha,
                    color=colour,
                    linewidths=0,
                    rasterized=True,
                )

            # One reference ring at zero delay, without a label on the plot.
            clock.plot(
                ring_angles,
                np.full_like(ring_angles, BASE_RADIUS),
                color=ZERO_RING_COLOUR,
                linewidth=0.8,
                zorder=3,
            )
            # Paper underlay first, then the bootstrap band, then the p90 line.
            clock.plot(profile_angles, line, color=style.PAPER, linewidth=2.8, zorder=4)
            clock.fill_between(
                profile_angles,
                lower,
                upper,
                color=style.INK,
                alpha=0.22,
                linewidth=0,
                zorder=4.5,
            )
            clock.plot(profile_angles, line, color="black", linewidth=1.05, zorder=5)

            for tick in ring_ticks:
                clock.plot(
                    ring_angles,
                    np.full_like(ring_angles, ring_base + float(tick) * ring_scale),
                    color=style.AXIS if tick == 0 else style.RULE,
                    linewidth=0.6,
                    zorder=1,
                )
            # Stack volume segments outward in the clock's radial band order.
            cumulative = np.zeros(len(hours))
            for column, (colour, alpha) in enumerate(
                zip(BAND_COLOURS, RING_ALPHAS, strict=True)
            ):
                lengths = band_counts[column].to_numpy(dtype=np.float64) * ring_scale
                clock.bar(
                    bar_angles,
                    lengths,
                    width=bar_width,
                    bottom=ring_base + cumulative,
                    color=colour,
                    alpha=alpha,
                    linewidth=0,
                    zorder=2,
                )
                cumulative += lengths

            for hour in (minimum, peak):
                angle = float(bar_angles[hour])
                clock.text(
                    angle,
                    ring_base + float(cumulative[hour]) + 0.3,
                    style.format_percent(float(shares.loc[hour]), lang, 1),
                    ha=(
                        "left"
                        if np.sin(angle) > 0.3
                        else "right"
                        if np.sin(angle) < -0.3
                        else "center"
                    ),
                    va="center",
                    color=style.LATE,
                    fontsize=style.TICK_SIZE,
                    fontweight="semibold",
                )
            for angle, label in zip(hour_angles, hour_labels, strict=True):
                clock.text(
                    float(angle),
                    hour_label_radius,
                    label,
                    ha="center",
                    va="center",
                    color=style.MUTED,
                    fontsize=style.TICK_SIZE,
                )

            # Resolve the square polar axes before measuring data radii in pixels.
            clock.apply_aspect()
            centre = clock.transData.transform((0, 0))
            heights = [
                float(centre[1])
                + float(np.hypot(*(clock.transData.transform((0, radius)) - centre)))
                for radius in edge_radii
            ]
            px_per_unit = float(np.hypot(*(clock.transData.transform((0, 1)) - centre)))
            fig_width, fig_height = fig.get_size_inches()
            width_px = float(fig_width) * fig.dpi
            height_px = float(fig_height) * fig.dpi
            x_px = (style.MARGIN + 4) * px_per_point
            bar_px = 9 * px_per_point
            key_x = x_px / width_px
            text_x = (x_px + bar_px + 5 * px_per_point) / width_px

            # Key 1: 90th-percentile line above the delay colour bar.
            line_y = heights[-1] + 52 * px_per_point
            fig.add_artist(
                Line2D(
                    [key_x, key_x + bar_px / width_px],
                    [line_y / height_px, line_y / height_px],
                    transform=fig.transFigure,
                    color="black",
                    linewidth=1.05,
                    path_effects=[withStroke(linewidth=2.8, foreground=style.PAPER)],
                )
            )
            fig.text(
                text_x,
                line_y / height_px,
                copy["line_key"],
                va="center",
                fontsize=8,
                color=style.SUBTLE,
                linespacing=1.3,
            )

            # Key 2: delay colour bar reproducing the clock's radial scale.
            for colour, y0, y1 in zip(
                BAND_COLOURS, heights[:-1], heights[1:], strict=True
            ):
                fig.add_artist(
                    Rectangle(
                        (key_x, y0 / height_px),
                        bar_px / width_px,
                        (y1 - y0) / height_px,
                        transform=fig.transFigure,
                        facecolor=colour,
                        edgecolor=style.PAPER,
                        linewidth=0.8,
                    )
                )
            edge_labels = [
                copy["on_time"]
                if edge == 0
                else f"{'\N{MINUS SIGN}' if edge < 0 else '+'}{abs(edge)} min"
                if abs(edge) < MINUTES_PER_HOUR
                else f"+{edge // MINUTES_PER_HOUR} h {copy['or_more']}"
                if edge == LATE_CLIP
                else f"+{edge // MINUTES_PER_HOUR} h"
                for edge in edges
            ]
            for y_px, label in zip(heights, edge_labels, strict=True):
                fig.text(
                    text_x,
                    y_px / height_px,
                    label,
                    va="center",
                    fontsize=8,
                    color=style.SUBTLE,
                )
            fig.text(
                key_x,
                (heights[-1] + 16 * px_per_point) / height_px,
                copy["delay_title"],
                va="bottom",
                fontsize=8,
                fontweight="semibold",
                color=style.INK,
            )

            # Key 3: outer-ring volume ruler at the ring's exact radial scale.
            ring_title_y = heights[0] - 34 * px_per_point
            fig.text(
                key_x,
                ring_title_y / height_px,
                copy["ring_title"],
                va="top",
                fontsize=8,
                fontweight="semibold",
                color=style.INK,
            )
            fig.text(
                key_x,
                (ring_title_y - 12 * px_per_point) / height_px,
                copy["ring_subtitle"],
                va="top",
                fontsize=8,
                color=style.SUBTLE,
            )
            ruler_top = ring_title_y - 30 * px_per_point
            longest = float(ring_ticks[-1]) * ring_scale * px_per_unit
            ruler_base = ruler_top - longest
            y_cursor = ruler_base
            for colour, alpha, fraction in zip(
                BAND_COLOURS, RING_ALPHAS, band_fractions, strict=True
            ):
                segment_height = float(fraction) * longest
                fig.add_artist(
                    Rectangle(
                        (key_x, y_cursor / height_px),
                        bar_px / width_px,
                        segment_height / height_px,
                        transform=fig.transFigure,
                        facecolor=colour,
                        alpha=alpha,
                        linewidth=0,
                    )
                )
                y_cursor += segment_height
            for tick in ring_ticks:
                y_tick = ruler_base + float(tick) * ring_scale * px_per_unit
                tick_label = (
                    "0"
                    if tick == 0
                    else copy["thousands"].format(
                        thousands=style.format_number(float(tick) / 1_000, lang, 0)
                    )
                )
                fig.add_artist(
                    Line2D(
                        [key_x, (x_px + bar_px + 3 * px_per_point) / width_px],
                        [y_tick / height_px, y_tick / height_px],
                        transform=fig.transFigure,
                        color=style.AXIS if tick == 0 else style.RULE,
                        linewidth=0.8,
                    )
                )
                fig.text(
                    text_x,
                    y_tick / height_px,
                    tick_label,
                    va="center",
                    fontsize=8,
                    color=style.SUBTLE,
                )

            tick_label_room = 26 / (72 * fig.get_figwidth())
            trend = fig.add_axes(
                (left + tick_label_room, bottom, width - tick_label_room, panel_height)
            )
            caption_base = bottom + panel_height + 8 / height_points
            fig.text(
                left,
                caption_base,
                copy["panel_note"],
                fontsize=8,
                color=style.MUTED,
                va="bottom",
            )
            fig.text(
                left,
                caption_base + 13 / height_points,
                copy["panel"],
                fontsize=style.TICK_SIZE,
                fontweight="semibold",
                va="bottom",
            )
            trend.set_axisbelow(True)
            trend.grid(axis="y", color=style.RULE, linewidth=0.6)
            trend.fill_between(
                hours,
                adjusted_lower,
                adjusted_upper,
                color=style.INK,
                alpha=0.07,
                linewidth=0,
            )
            trend.plot(
                hours,
                adjusted_shares,
                color=style.INK,
                linewidth=1.0,
                linestyle=(0, (4, 2.2)),
            )
            trend.fill_between(
                hours,
                bootstrap_lower,
                bootstrap_upper,
                color=style.LATE,
                alpha=0.2,
                linewidth=0,
            )
            trend.plot(hours, shares, color=style.LATE, linewidth=1.6)
            trend.scatter(hours, shares, s=9, color=style.LATE, zorder=3)
            for hour in (minimum, peak):
                trend.scatter(
                    [hour], [float(shares.loc[hour])], s=42, color=style.LATE, zorder=4
                )
                trend.annotate(
                    style.format_percent(float(shares.loc[hour]), lang, 1),
                    (hour, float(bootstrap_upper.loc[hour])),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=style.LATE,
                    fontsize=style.TICK_SIZE,
                    fontweight="semibold",
                )
            # Place the adjusted peak value in the open space below both curves.
            adjusted_peak_lower = float(adjusted_lower.loc[peak])
            trend.annotate(
                style.format_percent(float(adjusted_shares.loc[peak]), lang, 1),
                (peak, adjusted_peak_lower),
                xytext=(peak, adjusted_peak_lower - 0.055),
                textcoords="data",
                ha="center",
                va="top",
                color=style.INK,
                fontsize=8.5,
                arrowprops={
                    "arrowstyle": "-",
                    "color": style.INK,
                    "linewidth": 0.6,
                    "shrinkA": 1,
                    "shrinkB": 2,
                },
            )
            last = int(hours[-1])
            trend.text(
                last + 0.35,
                float(shares.loc[last]),
                copy["observed"],
                color=style.LATE,
                fontsize=8.5,
                va="center",
                fontweight="semibold",
            )
            trend.text(
                last + 0.35,
                float(adjusted_shares.loc[last]),
                copy["adjusted"],
                color=style.INK,
                fontsize=8.5,
                va="center",
            )
            y_top = float(bootstrap_upper.max()) + 0.035
            y_ticks = np.arange(0, y_top, 0.05)
            trend.set_xlim(-0.5, last + 2.6)
            trend.set_ylim(0, y_top)
            trend.set_yticks(
                y_ticks,
                [style.format_percent(float(tick), lang, 0) for tick in y_ticks],
            )
            trend.set_xticks(tick_hours, hour_labels)
            trend.tick_params(length=0, labelsize=style.TICK_SIZE, colors=style.MUTED)
            trend.spines[["top", "left", "right"]].set_visible(False)
            trend.spines["bottom"].set_color(style.AXIS)
            trend.spines["bottom"].set_linewidth(0.65)

            alt_text.append(f"## {heading}\n\n{copy['alt']}\n")
            if not web:
                fig.savefig(FIGURES_DIR / f"{STEM}_{lang}.png")
                continue
            for field, text in fig.dataverso_caption.items():  # type: ignore[attr-defined]
                record[field][lang] = text
            record["alt"][lang] = " ".join(copy["alt"].split())
            style.save_web(fig, WEB_DIR / f"{STEM}_{lang}.svg", STEM)

    if web:
        records = {
            STEM: {
                field: dict(sorted(texts.items())) for field, texts in record.items()
            }
        }
        (WEB_DIR / "figures.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        (FIGURES_DIR / f"{STEM}_alt.md").write_text(
            "\n".join(alt_text), encoding="utf-8"
        )


if __name__ == "__main__":
    main(web=sys.argv[1:] == ["--web"])
