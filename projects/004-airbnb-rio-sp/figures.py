"""Draw the bilingual validation, REC difference and SHAP figures."""

import json
import sys
from pathlib import Path
from textwrap import fill

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde  # type: ignore[import-untyped]

import house_style as style
from analysis.bootstrap import Floats

PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
WEB = PROJECT / "web"
CITIES = ("rio-de-janeiro", "são-paulo")
CITY_NAMES = ("Rio de Janeiro", "São Paulo")
CITY_RAMPS = (style.RIO_RAMP, style.SP_RAMP)
STEMS = ("01_rec_difference", "02_ladder", "03_shap_families")

# Wrap to the available measure in the two IBM Plex faces used by the frame.
SUBTITLE_WIDTHS = {"pt": 88, "en": 89}
NOTE_WIDTHS = {"pt": 126, "en": 130}
# Balance both subtitle lines in the SHAP figure without leaving an isolated word.
SHAP_SUBTITLE_WIDTHS = {"pt": 92, "en": 95}
# Separate adjacent city keys without changing their alignment.
CITY_KEY_GAP = 23
# A small key marker and gap leave the glyphs distinct from the adjoining text.
KEY_MARKER, KEY_INSET = 5, 12
# Reader-facing annotation styles, in points, shared across the plot types.
KEY_SIZE, SMALL_LABEL, SUBHEAD_SIZE = 10, 8.5, 9
TICK_LENGTH, TICK_PAD, LABEL_PAD, AXIS_WIDTH = 3, 4, 5, 0.8

# Each quantile dot represents two in every hundred listings.
N_DOTS = 50
# Match the reference's pitches and leave a paper gap between neighbouring dots.
DOT_PITCH, DOT_DIAMETER, DOT_EDGE = 17, 0.88, 0.5
# Separate the first dot from the vertical interval mark.
DOT_START = 6
# Resolve the smooth Scott outline at a finer pitch than the nearest stack of dots.
DENSITY_POINTS = 240
# The translucent fill sits beneath the solid quantile marks.
DENSITY_FILL, DENSITY_LINE, DENSITY_ALPHA = 0.35, 0.9, 0.85
# Outer and inner bars distinguish the central 80% and the middle half.
INTERVAL_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
INTERVAL_WIDTHS, MEDIAN_EDGE, MEDIAN_SIZE = (1.1, 4.2), 1.4, 34
# Leave space for explanatory labels in the left gutter and the two rows below.
LADDER_GUTTER, LADDER_FOOT, LADDER_KEY = 0.108, 0.170, 0.067
# In each rung, leave a small inset and about half a column per city.
LADDER_INSET, LADDER_CITY_GAP = 24, 0.48
# Place the two shared label baselines 34 pixels apart at slide resolution.
LADDER_MDAPE_Y, LADDER_RUNG_Y = 0.122, 0.067
LADDER_BASELINE_GAP_PX = 34
# Give the ratio of one more weight, and set both price guides midway across a band.
LADDER_PRICE_LINE, PRICE_GUIDE_POWER, PRICE_LABEL_DROP = 1.0, 1.5, 8
# Distinct bar lengths and an open marker reproduce the interval key at label size.
LADDER_KEY_BARS, LADDER_KEY_MEDIAN = (30, 13), 6
# Match the weight and size of the MdAPE labels and rung headings.
LADDER_HEADING_SIZE = 11

# A round margin near the typical MdAPE (about 14% to 33% across rungs).
CALLOUT_MARGIN = 0.20
# Compare random listing validation with the transfer to another city.
REC_RUNGS = (1, 4)
# Put the city labels, headers, axes and inter-panel gaps outside the data marks.
REC_LABEL, REC_HEADER, REC_AXES = 0.14, 0.075, 0.13
REC_HGAP, REC_VGAP = 0.055, 0.05
# Reserve space for two key rows and a gap below the x-axis labels.
REC_KEY = 0.10
# The narrow inner band has the most pigment against the paper.
FAN_LEVELS, FAN_STRENGTHS, FAN_EDGE = (95, 80, 50), (0.13, 0.22, 0.34), 0.4
# Differences within about one point read as neither model ahead.
SIGN_BLEND_POINTS = 1.0
# Keep a dark zero reference, a stronger estimate and a lighter dotted guide.
REC_ZERO, REC_LINE, REC_GUIDE, REC_DASH = 0.9, 2.0, 0.8, (2, 2.5)
# The paper edge separates the callout dot from its band and guide.
REC_DOT_SIZE, REC_DOT_EDGE = 30, 1.2
# Place a prominent callout just inside the upper-right corner of the panel.
REC_CORNER, REC_NUMBER_SIZE = 0.985, 20
# One y tick per ten listings per hundred; the top clearance fits the callout.
REC_Y_STEP, REC_Y_HEADROOM, REC_Y_FOOTROOM = 10, 0.10, 0.10
# Inset the end tick so its label stays within the right frame margin.
REC_RIGHT_PAD = 27
# Keep the subheading below 12 pt panels and the REC grid lighter than the curve.
REC_SUB_Y, REC_HEADING_SIZE, REC_GRID_WIDTH = 0.039, 12, 0.55
# Lay out two compact legend rows, measured within the central frame.
REC_KEY_ROWS = (0.70, 0.20)
REC_KEY_SERIES = (0.253, 0.034, 0.045)
REC_KEY_BANDS = ((0.030, 0.020, 0.010), 0.037, 0.047)
REC_KEY_NUMBER = (0.36, 0.407)

# Use rounded display thresholds close to the pooled sample's tertiles.
# Accommodates tertiles: 2 and 4.
GUEST_CUTS = (3, 5)
# Amenity count tertiles: 21 and 36.
AMENITY_CUTS = (21, 40)
# Reviews per month tertiles: 0.65 and 2 among observed values (0.363 and 1.703 with
# missing values set to zero for the lowest colour level).
REVIEW_CUTS = (0.5, 2)
# Nearby listing count tertiles: 874 and 2,029.
NEARBY_CUTS = (1000, 2000)
# Minimum stay tertiles: 1 and 2; distinguish a single night and at least five nights.
STAY_CUTS = (2, 5)
# Superhost tertiles: 0 and 1; the binary indicator has only two levels.
SUPERHOST_CUTS = (1,)
# Store the column names explicitly because the importance table uses a space in
# "nearby listings", whereas the sample uses an underscore.
FAMILIES = {
    "structure": ("contribution_structure", "accommodates", GUEST_CUTS),
    "amenity": ("contribution_amenity", "amenity_count", AMENITY_CUTS),
    "reviews": ("contribution_reviews", "reviews_per_month", REVIEW_CUTS),
    "nearby listings": ("contribution_nearby_listings", "nearby_listings", NEARBY_CUTS),
    "calendar": ("contribution_calendar", "minimum_stay", STAY_CUTS),
    "host": ("contribution_host", "host_is_superhost", SUPERHOST_CUTS),
}
# Interpret ratios in this range as twice as much for the headline.
DOUBLE_RANGE = (1.8, 2.2)
# Make stacks legible and keep them within their half of each row.
SWARM_PITCH, SWARM_SIZE, SWARM_EDGE = 9.5, 13, 0.3
SWARM_START, SWARM_STEP, SWARM_HEIGHT = 3, 0.92, 0.44
# Leave one dot pitch at the sample extrema and room for unbroken level keys.
SWARM_PAD, SWARM_GUTTER, SWARM_RIGHT = 1, 0.41, 0.105
# Keep the title key, axis title and both city values clear of the swarm.
SWARM_KEY, SWARM_FOOT, SWARM_FACTOR_OFFSET = 0.060, 0.085, 0.20
# Fix the draw order without giving any shade priority in overlapping stacks.
SWARM_SEED = 4004
# Keep the family, colour and level labels aligned within their row.
SWARM_NAME_Y, SWARM_VAR_Y, SWARM_LEVEL_Y = 0.31, 0.075, 0.18
SWARM_NAME_SIZE, SWARM_FACTOR_SIZE, SWARM_ZERO = 11.5, 10.5, 0.9

PT = {
    "source": "Fonte: Inside Airbnb (CC BY 4.0), dados coletados em setembro de 2026.",
    "ladder_title": (
        "Na troca de cidade, o LightGBM subestima as\ndiárias do Rio e superestima "
        "as de São Paulo"
    ),
    "ladder_subtitle": (
        "Diária prevista pelo LightGBM dividida pela anunciada, na validação cruzada "
        "por "
        "anúncio, anfitrião e bairro e na transferência entre cidades. "
        "Cada ponto: {dot_share} dos anúncios"
    ),
    "ladder_note": (
        "Nota: LightGBM com perda L1 sobre o log da diária, média de três sementes; "
        "validação cruzada agrupada (GroupKFold) por anfitrião e por bairro, cinco "
        "partições; na transferência, o modelo é treinado com os anúncios de uma "
        "cidade e avaliado nos da outra. Pontos: {dots} quantis; contorno: "
        "densidade por kernel gaussiano "
        "(regra de Scott); traços: percentis {percentiles}. Erro percentual absoluto "
        "mediano (MdAPE)."
    ),
    "rung_1": "Anúncio novo",
    "rung_2": "Anfitrião novo",
    "rung_3": "Bairro novo",
    "rung_4": "Outra cidade",
    "rung_1_sub": "validação aleatória",
    "rung_2_sub": "agrupada por anfitrião",
    "rung_3_sub": "agrupada por bairro",
    "rung_4_sub": "transferência",
    "listed": "diária\nanunciada",
    "over": "↑ acima\ndo preço",
    "under": "↓ abaixo\ndo preço",
    "mdape": "erro\npercentual\nmediano",
    "intervals": "metade e {central} centrais",
    "median": "mediana",
    "rec_title": (
        "Nas curvas REC, o LightGBM só supera com\nclareza a ridge dentro da mesma "
        "cidade"
    ),
    "rec_subtitle": (
        "Diferença entre as curvas REC do LightGBM e da regressão ridge: anúncios a "
        "mais, de cada {hundred}, com erro percentual absoluto até cada margem, "
        "com intervalos simultâneos"
    ),
    "rec_note": (
        "Nota: curvas REC (Bi e Bennett, 2003) sobre o erro médio de três sementes, "
        "nos mesmos anúncios para os dois modelos. Intervalos simultâneos sup-t "
        "(Montiel Olea e Plagborg-Møller, 2019), que cobrem a curva inteira, por "
        "reamostragem cruzada de anfitriões e bairros (Owen, 2007), {replicates} "
        "réplicas."
    ),
    "rec_x": "margem de erro na diária prevista",
    "rec_lgbm": "↑ LightGBM melhor",
    "rec_ridge": "↓ ridge melhor",
    "rec_levels": "intervalos de {levels}",
    "rec_callout": "diferença na margem de {margin}",
    "shap_title": (
        "Nos valores SHAP, tamanho e tipo do imóvel\npesam no Rio {ratio} do que em "
        "São Paulo"
    ),
    "shap_web_title": (
        "Tamanho e tipo do imóvel: fatores SHAP de \u00d7{rio} no Rio e "
        "\u00d7{sp} em São Paulo"
    ),
    "double": "o dobro",
    "more_than_double": "mais que o dobro",
    "shap_subtitle": (
        "Contribuição SHAP (TreeSHAP) de cada grupo de variáveis à diária prevista "
        "pelo "
        "LightGBM, em {size} anúncios por cidade; quanto mais escuro o ponto, maior o "
        "valor da variável indicada"
    ),
    "shap_note": (
        "Nota: valores SHAP exatos do LightGBM, média de três sementes, somados por "
        "grupo; \u00d71 é o valor de base do modelo de cada cidade. Pontos: {size} "
        "anúncios "
        "sorteados por cidade; |SHAP| médio: em todos os anúncios, como fator. "
        "Sem avaliações conta como menos de {review_cut} por mês. Altura ajustada "
        "em cada linha. Atribuição, não efeito causal."
    ),
    "shap_x": (
        "contribuição SHAP, como fator da diária prevista (\u00d71 = valor de base)"
    ),
    "shap_rio": "Rio de Janeiro, acima",
    "shap_sp": "São Paulo, abaixo",
    "shap_mean": "|SHAP| médio",
    "shap_colour": "cor: {variable}",
    "structure": "Tamanho e tipo",
    "structure_variable": "hóspedes",
    "structure_levels": "até 2|3 a 4|5 ou mais",
    "amenity": "Comodidades",
    "amenity_variable": "itens",
    "amenity_levels": "até 20|21 a 39|40 ou mais",
    "reviews": "Avaliações",
    "reviews_variable": "avaliações por mês",
    "reviews_levels": "menos de 0,5|0,5 a 2|2 ou mais",
    "nearby listings": "Vizinhança",
    "nearby listings_variable": "anúncios a 1 km",
    "nearby listings_levels": "menos de 1 mil|1 a 2 mil|2 mil ou mais",
    "calendar": "Calendário",
    "calendar_variable": "estadia mínima",
    "calendar_levels": "1 noite|2 a 4|5 ou mais",
    "host": "Anfitrião",
    "host_variable": "superhost",
    "host_levels": "não|sim",
    "and": " e ",
}
EN = {
    "source": "Source: Inside Airbnb (CC BY 4.0), September 2026 snapshots.",
    "ladder_title": (
        "Across cities, LightGBM underestimates\nRio's prices and overestimates "
        "São Paulo's"
    ),
    "ladder_subtitle": (
        "Price predicted by LightGBM divided by the listed price, under "
        "cross-validation by listing, host and neighbourhood and in transfer between "
        "cities. Each dot: {dot_share} of listings"
    ),
    "ladder_note": (
        "Note: LightGBM with L1 loss on log price, mean of three seeds; grouped "
        "cross-validation (GroupKFold) by host and by neighbourhood, five folds; in "
        "transfer, the model is trained on one city's listings and evaluated on the "
        "other's. "
        "Dots: {dots} quantiles; outline: Gaussian kernel density (Scott's rule); "
        "bars: "
        "{percentiles} percentiles. Median absolute percentage error (MdAPE)."
    ),
    "rung_1": "New listing",
    "rung_2": "New host",
    "rung_3": "New neighbourhood",
    "rung_4": "Other city",
    "rung_1_sub": "random validation",
    "rung_2_sub": "grouped by host",
    "rung_3_sub": "grouped by neighbourhood",
    "rung_4_sub": "transfer",
    "listed": "listed price",
    "over": "↑ above\nthe price",
    "under": "↓ below\nthe price",
    "mdape": "median\npercentage\nerror",
    "intervals": "middle half and middle {central}",
    "median": "median",
    "rec_title": (
        "On REC curves, LightGBM clearly beats ridge\nonly within the same city"
    ),
    "rec_subtitle": (
        "Difference between the REC curves of LightGBM and ridge regression: extra "
        "listings, out of {hundred}, with absolute percentage error up to each margin, "
        "with simultaneous intervals"
    ),
    "rec_note": (
        "Note: REC curves (Bi and Bennett, 2003) on the three-seed mean error, on "
        "the same listings for both models. Simultaneous sup-t intervals (Montiel "
        "Olea and Plagborg-Møller, 2019), which cover the whole curve, from a crossed "
        "bootstrap of hosts and neighbourhoods (Owen, 2007), {replicates} replicates."
    ),
    "rec_x": "error margin on the predicted price",
    "rec_lgbm": "↑ LightGBM better",
    "rec_ridge": "↓ ridge better",
    "rec_levels": "{levels} intervals",
    "rec_callout": "difference at the {margin} margin",
    "shap_title": (
        "In SHAP values, size and property type weigh\n{ratio} in Rio as in São Paulo"
    ),
    "shap_web_title": (
        "Size and property type: SHAP factors of \u00d7{rio} in Rio and "
        "\u00d7{sp} in São Paulo"
    ),
    "double": "twice as much",
    "more_than_double": "more than twice as much",
    "shap_subtitle": (
        "SHAP contribution (TreeSHAP) of each feature group to the price predicted by "
        "LightGBM, for {size} listings per city; the darker the dot, the higher the "
        "listing's value on the variable shown"
    ),
    "shap_note": (
        "Note: exact LightGBM SHAP values, mean of three seeds, summed by group; "
        "\u00d71 "
        "is each city model's base value. Dots: {size} listings sampled per city; "
        "mean |SHAP|: over all listings, as a factor. No reviews counts as under "
        "{review_cut} a month. Height adjusted within each row. Attribution, not a "
        "causal effect."
    ),
    "shap_x": (
        "SHAP contribution as a factor of the predicted price (\u00d71 = base value)"
    ),
    "shap_rio": "Rio de Janeiro, above",
    "shap_sp": "São Paulo, below",
    "shap_mean": "mean |SHAP|",
    "shap_colour": "colour: {variable}",
    "structure": "Size and type",
    "structure_variable": "guests",
    "structure_levels": "up to 2|3 to 4|5 or more",
    "amenity": "Amenities",
    "amenity_variable": "items",
    "amenity_levels": "up to 20|21 to 39|40 or more",
    "reviews": "Reviews",
    "reviews_variable": "reviews per month",
    "reviews_levels": "under 0.5|0.5 to 2|2 or more",
    "nearby listings": "Nearby listings",
    "nearby listings_variable": "listings within 1 km",
    "nearby listings_levels": "under 1,000|1,000 to 2,000|2,000 or more",
    "calendar": "Calendar",
    "calendar_variable": "minimum stay",
    "calendar_levels": "1 night|2 to 4|5 or more",
    "host": "Host",
    "host_variable": "superhost",
    "host_levels": "no|yes",
    "and": " and ",
}
COPY = {"pt": PT, "en": EN}


def _frame(
    fig: Figure,
    lang: str,
    title: str,
    subtitle: str,
    note: str,
    *,
    subtitle_width: int | None = None,
    draw: bool = True,
) -> tuple[float, float, float, float]:
    frame = style.frame(
        fig,
        title=title,
        subtitle=fill(subtitle, subtitle_width or SUBTITLE_WIDTHS[lang]),
        source=COPY[lang]["source"],
        note=fill(note, NOTE_WIDTHS[lang]),
        draw=draw,
    )
    # Keep the selected line breaks when a language needs a slightly wider measure.
    available = frame[2] * fig.get_figwidth() * fig.dpi
    for text in fig.texts[:2]:
        measured = text.get_window_extent().width
        if measured > available:
            text.set_fontsize(float(text.get_fontsize()) * available / measured)
    return frame


def _join(items: list[str], lang: str) -> str:
    return COPY[lang]["and"].join((", ".join(items[:-1]), items[-1]))


def _factor(value: float, lang: str, decimals: int) -> str:
    return f"\u00d7{style.format_number(value, lang, decimals)}"


def _signed(value: float, lang: str, decimals: int) -> str:
    rounded = round(value, decimals)
    sign = "+" if rounded > 0 else "\N{MINUS SIGN}" if rounded < 0 else ""
    return sign + style.format_number(abs(value), lang, decimals)


def _log_ticks(low: float, high: float, lang: str) -> tuple[Floats, list[str]]:
    powers = np.arange(np.ceil(low / np.log(2)), np.floor(high / np.log(2)) + 1)
    return powers * np.log(2), [
        _factor(2.0**power, lang, max(0, -int(power))) for power in powers
    ]


def _dot_key(
    fig: Figure,
    x: float,
    y: float,
    label: str,
    colour: str,
    *,
    size: float,
    key_colour: str | None = None,
    weight: str = "normal",
) -> float:
    px = fig.get_figwidth() * fig.dpi
    fig.add_artist(
        Line2D(
            [x + KEY_MARKER / px],
            [y],
            transform=fig.transFigure,
            marker="o",
            markersize=KEY_MARKER,
            markeredgewidth=0,
            color=key_colour or colour,
            linestyle="none",
        )
    )
    text = fig.text(
        x + (KEY_MARKER + KEY_INSET) / px,
        y,
        label,
        va="center",
        color=colour,
        fontsize=size,
        fontweight=weight,
        parse_math=False,
    )
    return float(text.get_window_extent().x1) / px


def _ladder_alt(
    lang: str,
    rungs: list[int],
    medians: dict[tuple[str, int], float],
    mdapes: dict[tuple[str, int], float],
) -> str:
    copy = COPY[lang]
    series = [
        ", ".join(style.format_percent(mdapes[city, rung], lang, 1) for rung in rungs)
        for city in CITIES
    ]
    transfer = [_factor(medians[city, rungs[-1]], lang, 2) for city in CITIES]
    return copy["ladder_alt"].format(
        rio=series[0],
        sp=series[1],
        rio_transfer=transfer[0],
        sp_transfer=transfer[1],
        dots=N_DOTS,
        share=style.format_percent(1 / N_DOTS, lang, 0),
    )


def draw_ladder(fig: Figure, lang: str, *, framed: bool = True) -> str:
    """Draw paired quantile dot stacks on log price ratios; return alt text."""
    copy = COPY[lang]
    predictions = pd.read_parquet(
        RESULTS / "listing_predictions.parquet", filters=[("model", "==", "lgbm")]
    )
    price = predictions["log_price"].to_numpy(dtype=np.float64)
    seeds = predictions.filter(like="prediction_seed_").to_numpy(dtype=np.float64)
    predictions["log_ratio"] = seeds.mean(axis=1) - price
    grouped = {
        (str(city), int(str(rung))): rows["log_ratio"].to_numpy(dtype=np.float64)
        for (city, rung), rows in predictions.groupby(["city", "rung"], observed=True)
    }
    rungs = sorted({rung for _, rung in grouped})
    quantile_positions = (np.arange(N_DOTS) + 0.5) / N_DOTS
    dots = {
        key: np.quantile(values, quantile_positions) for key, values in grouped.items()
    }
    ladder = pd.read_csv(RESULTS / "ladder.csv").query(
        "model == 'lgbm' and metric == 'mdape'"
    )
    mdapes = {
        (str(city), int(rung)): float(estimate)
        for city, rung, estimate in zip(
            ladder["city"],
            ladder["rung"].to_numpy(dtype=np.int64),
            ladder["estimate"].to_numpy(dtype=np.float64),
            strict=True,
        )
    }
    percentiles = [
        f"{round(100 * q)}{'th' if lang == 'en' else ''}"
        for i, q in enumerate(INTERVAL_QUANTILES)
        if i != len(INTERVAL_QUANTILES) // 2
    ]
    x, y, w, h = _frame(
        fig,
        lang,
        copy["ladder_title"],
        copy["ladder_subtitle"].format(
            dot_share=style.format_percent(1 / N_DOTS, lang, 0)
        ),
        copy["ladder_note"].format(dots=N_DOTS, percentiles=_join(percentiles, lang)),
        draw=framed,
    )
    px, py = fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi
    data_x, data_y = x + w * LADDER_GUTTER, y + h * LADDER_FOOT
    data_w = w * (1 - LADDER_GUTTER)
    available_height = h * (1 - LADDER_KEY - LADDER_FOOT)
    # Align both extreme dots to bin centres and leave exactly half a bin outside.
    rows = int(available_height * py / DOT_PITCH)
    data_h = rows * DOT_PITCH / py
    low = min(float(points.min()) for points in dots.values())
    high = max(float(points.max()) for points in dots.values())
    bin_width = (high - low) / (rows - 1)
    ax = fig.add_axes((data_x, data_y, data_w, data_h))
    ax.set_ylim(low - bin_width / 2, high + bin_width / 2)
    ax.set_xlim(0, data_w * px)
    ax.set_axis_off()

    ticks, labels = _log_ticks(*ax.get_ylim(), lang)
    for tick, label in zip(ticks, labels, strict=True):
        at_price = tick == 0
        ax.axhline(
            tick,
            color=style.AXIS if at_price else style.RULE,
            lw=LADDER_PRICE_LINE if at_price else style.RULE_WIDTH,
            zorder=0,
        )
        ax.annotate(
            label,
            (0, tick),
            xycoords=("axes fraction", "data"),
            xytext=(-TICK_PAD, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=style.TICK_SIZE,
            color=style.INK if at_price else style.SUBTLE,
            fontweight="semibold" if at_price else "normal",
        )
    ax.annotate(
        copy["listed"],
        (0, 0),
        xycoords=("axes fraction", "data"),
        xytext=(-TICK_PAD, -PRICE_LABEL_DROP),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=SMALL_LABEL,
        color=style.SUBTLE,
        linespacing=1,
    )
    for name, sign in (("over", 1), ("under", -1)):
        ax.text(
            x,
            sign * PRICE_GUIDE_POWER * np.log(2),
            copy[name],
            transform=mpl.transforms.blended_transform_factory(
                fig.transFigure, ax.transData
            ),
            va="center",
            fontsize=SMALL_LABEL,
            color=style.SUBTLE,
            linespacing=1,
        )

    cell = data_w * px / len(rungs)
    diameter_pt = DOT_DIAMETER * DOT_PITCH * 72 / fig.dpi
    medians = {}
    for col, rung in enumerate(rungs):
        first = col * cell + LADDER_INSET
        for city_index, (city, ramp) in enumerate(zip(CITIES, CITY_RAMPS, strict=True)):
            start = first + city_index * LADDER_CITY_GAP * cell
            values = grouped[city, rung]
            bins, counts = np.unique(
                np.rint((dots[city, rung] - low) / bin_width).astype(int),
                return_counts=True,
            )
            x_dots = (
                start
                + DOT_START
                + DOT_PITCH * np.concatenate([np.arange(count) for count in counts])
            )
            y_dots = np.repeat(low + bins * bin_width, counts)
            density_y = np.linspace(
                y_dots.min() - bin_width / 2,
                y_dots.max() + bin_width / 2,
                DENSITY_POINTS,
            )
            density_x = (
                start
                + DOT_START
                + N_DOTS * gaussian_kde(values)(density_y) * (bin_width * DOT_PITCH)
            )
            ax.fill_betweenx(
                density_y,
                start,
                density_x,
                color=ramp[0],
                alpha=DENSITY_FILL,
                linewidth=0,
            )
            ax.scatter(
                x_dots,
                y_dots,
                s=diameter_pt**2,
                c=ramp[1],
                edgecolors=style.PAPER,
                linewidths=DOT_EDGE,
                clip_on=False,
                zorder=3,
            )
            ax.plot(
                density_x,
                density_y,
                color=ramp[2],
                lw=DENSITY_LINE,
                alpha=DENSITY_ALPHA,
                zorder=4,
            )
            p10, p25, p50, p75, p90 = np.quantile(values, INTERVAL_QUANTILES)
            ax.vlines(
                [start, start],
                [p10, p25],
                [p90, p75],
                colors=ramp[2],
                linewidths=INTERVAL_WIDTHS,
                capstyle="butt",
                zorder=5,
            )
            ax.scatter(
                [start],
                [p50],
                s=MEDIAN_SIZE,
                c=style.PAPER,
                edgecolors=ramp[2],
                linewidths=MEDIAN_EDGE,
                zorder=6,
            )
            medians[city, rung] = float(np.exp(p50))
            fig.text(
                data_x + start / px,
                y + LADDER_MDAPE_Y * h,
                style.format_percent(mdapes[city, rung], lang, 1),
                fontsize=LADDER_HEADING_SIZE,
                fontweight="semibold",
                color=ramp[2],
                va="center",
            )
        # Centre each label below its pair of city stacks.
        anchor = data_x + (col + 0.5) * cell / px
        rung_baseline = y + LADDER_RUNG_Y * h
        fig.text(
            anchor,
            rung_baseline,
            copy[f"rung_{rung}"],
            fontsize=LADDER_HEADING_SIZE,
            fontweight="semibold",
            ha="center",
            va="baseline",
        )
        fig.text(
            anchor,
            rung_baseline - LADDER_BASELINE_GAP_PX / py,
            copy[f"rung_{rung}_sub"],
            fontsize=SMALL_LABEL,
            color=style.SUBTLE,
            ha="center",
            va="baseline",
        )
    fig.text(
        x,
        y + LADDER_MDAPE_Y * h,
        copy["mdape"],
        fontsize=SMALL_LABEL,
        va="center",
        color=style.SUBTLE,
    )

    key_y = y + h
    key_x = x
    for name, ramp in zip(CITY_NAMES, CITY_RAMPS, strict=True):
        key_x = _dot_key(
            fig, key_x, key_y, name, ramp[2], size=KEY_SIZE, key_colour=ramp[1]
        )
        key_x += CITY_KEY_GAP / px
    text = fig.text(
        x + w,
        key_y,
        copy["median"],
        ha="right",
        va="center",
        fontsize=SMALL_LABEL,
        color=style.SUBTLE,
    )
    median_x = (text.get_window_extent().x0 - KEY_INSET - KEY_MARKER) / px
    fig.add_artist(
        Line2D(
            [median_x],
            [key_y],
            transform=fig.transFigure,
            marker="o",
            markersize=LADDER_KEY_MEDIAN,
            color=style.SUBTLE,
            markerfacecolor=style.PAPER,
            markeredgewidth=MEDIAN_EDGE,
            linestyle="none",
        )
    )
    central = style.format_percent(
        INTERVAL_QUANTILES[-1] - INTERVAL_QUANTILES[0], lang, 0
    )
    text = fig.text(
        median_x - 2 * KEY_INSET / px,
        key_y,
        copy["intervals"].format(central=central),
        ha="right",
        va="center",
        fontsize=SMALL_LABEL,
        color=style.SUBTLE,
    )
    bar_x = (text.get_window_extent().x0 - 2 * KEY_INSET) / px
    for height, width in zip(LADDER_KEY_BARS, INTERVAL_WIDTHS, strict=True):
        fig.add_artist(
            Line2D(
                [bar_x, bar_x],
                [key_y - height / (2 * py), key_y + height / (2 * py)],
                transform=fig.transFigure,
                lw=width,
                color=style.SUBTLE,
                solid_capstyle="butt",
            )
        )
    if lang == "en":
        print("Ladder median ratios and MdAPE by city (rungs in ascending order):")
        for city in CITIES:
            print(
                city,
                [round(medians[city, rung], 5) for rung in rungs],
                [round(100 * mdapes[city, rung], 5) for rung in rungs],
            )
    return _ladder_alt(lang, rungs, medians, mdapes)


def _rec_colours(points: Floats, strength: float) -> Floats:
    blend = (0.5 + 0.5 * np.tanh(points / SIGN_BLEND_POINTS))[:, None]
    colour = blend * np.array(to_rgb(style.LGBM)) + (1 - blend) * np.array(
        to_rgb(style.RIDGE)
    )
    return np.asarray(
        strength * colour + (1 - strength) * np.array(to_rgb(style.PAPER))
    )


def _rec_axes(
    ax: Axes,
    panel: pd.DataFrame,
    tick_margins: Floats,
    y_ticks: Floats,
    limits: tuple[float, float],
    lang: str,
    *,
    label_y: bool,
    label_x: bool,
) -> None:
    margin = panel["margin"].to_numpy(dtype=np.float64)
    points = 100 * panel["estimate"].to_numpy(dtype=np.float64)
    midpoints = (points[:-1] + points[1:]) / 2
    for coverage, strength in zip(FAN_LEVELS, FAN_STRENGTHS, strict=True):
        low = 100 * panel[f"lower_{coverage}"].to_numpy(dtype=np.float64)
        high = 100 * panel[f"upper_{coverage}"].to_numpy(dtype=np.float64)
        band = np.column_stack((margin, low, margin, high))
        quads = np.stack(
            (band[:-1, :2], band[1:, :2], band[1:, 2:], band[:-1, 2:]), axis=1
        )
        colours = _rec_colours(midpoints, strength)
        ax.add_collection(
            PolyCollection(
                list(quads),
                facecolors=colours,
                edgecolors=colours,
                linewidths=FAN_EDGE,
                antialiaseds=False,
                zorder=2,
            )
        )
    xy = np.column_stack((margin, points))
    ax.add_collection(
        LineCollection(
            list(np.stack((xy[:-1], xy[1:]), axis=1)),
            colors=_rec_colours(midpoints, 1),
            linewidths=REC_LINE,
            capstyle="round",
            zorder=4,
        )
    )
    ax.set_xlim(float(margin.min()), float(margin.max()))
    ax.set_ylim(*limits)
    ax.set_xticks(
        tick_margins, [style.format_percent(value, lang, 0) for value in tick_margins]
    )
    ax.set_yticks(y_ticks, [_signed(value, lang, 0) for value in y_ticks])
    ax.tick_params(
        axis="both",
        length=TICK_LENGTH,
        width=AXIS_WIDTH,
        color=style.AXIS,
        labelsize=style.TICK_SIZE,
        labelcolor=style.SUBTLE,
        pad=TICK_PAD,
        labelleft=label_y,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=style.RULE, linewidth=REC_GRID_WIDTH)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(style.AXIS)
        ax.spines[side].set_linewidth(AXIS_WIDTH)
    for label, value in zip(ax.get_xticklabels(), tick_margins, strict=True):
        if np.isclose(value, CALLOUT_MARGIN):
            label.set_fontweight("semibold")
            label.set_color(style.INK)
    if label_x:
        ax.set_xlabel(
            COPY[lang]["rec_x"],
            fontsize=style.TICK_SIZE,
            color=style.SUBTLE,
            labelpad=LABEL_PAD,
        )
    ax.axhline(0, color=style.INK, linewidth=REC_ZERO, zorder=3)
    point = float(points[margin == CALLOUT_MARGIN].item())
    colour = style.LGBM if point >= 0 else style.RIDGE
    ax.vlines(
        CALLOUT_MARGIN,
        limits[0],
        point,
        color=style.AXIS,
        linewidth=REC_GUIDE,
        linestyles=(0, REC_DASH),
        zorder=3,
    )
    ax.scatter(
        [CALLOUT_MARGIN],
        [point],
        s=REC_DOT_SIZE,
        c=colour,
        edgecolors=style.PAPER,
        linewidths=REC_DOT_EDGE,
        zorder=5,
    )
    ax.text(
        REC_CORNER,
        REC_CORNER,
        _signed(point, lang, 0),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=REC_NUMBER_SIZE,
        fontfamily=style.TITLE_FONT,
        fontweight="semibold",
        color=colour,
    )


def draw_rec_difference(fig: Figure, lang: str, *, framed: bool = True) -> str:
    """Draw the paired REC curves as a difference and simultaneous fan."""
    copy = COPY[lang]
    rec = pd.read_csv(RESULTS / "rec_differences.csv").loc[
        lambda df: df["rung"].isin(REC_RUNGS)
    ]
    assert CALLOUT_MARGIN in rec["margin"].unique()
    at_margin = rec.loc[rec["margin"].eq(CALLOUT_MARGIN)].set_index(["city", "rung"])
    summaries = {}
    for city in CITIES:
        for rung in REC_RUNGS:
            key = (city, rung)
            rows = at_margin.loc[[key]]
            summaries[key] = tuple(
                float(rows[col].item()) for col in ("estimate", "lower_95", "upper_95")
            )
    within = all(summaries[city, REC_RUNGS[0]][1] > 0 for city in CITIES)
    transfer = all(
        estimate < 0 or low <= 0 <= high
        for (city, rung), (estimate, low, high) in summaries.items()
        if rung == REC_RUNGS[-1]
    )
    if not (within and transfer):
        raise ValueError(f"REC headline checks failed at {CALLOUT_MARGIN}: {summaries}")
    manifest = json.loads(
        (RESULTS / "analysis_manifest.json").read_text(encoding="utf-8")
    )
    replicates = manifest["rec_differences"]["replicates"]
    x, y, w, h = _frame(
        fig,
        lang,
        copy["rec_title"],
        copy["rec_subtitle"].format(hundred=100),
        copy["rec_note"].format(replicates=style.format_number(replicates, lang, 0)),
        draw=framed,
    )
    low, high = 100 * float(rec["lower_95"].min()), 100 * float(rec["upper_95"].max())
    limits = (
        low - REC_Y_FOOTROOM * (high - low),
        float(
            np.ceil((high + REC_Y_HEADROOM * (high - low)) / REC_Y_STEP) * REC_Y_STEP
        ),
    )
    y_ticks = np.arange(
        np.ceil(limits[0] / REC_Y_STEP) * REC_Y_STEP, limits[1] + REC_Y_STEP, REC_Y_STEP
    )
    margins = np.arange(
        float(rec["margin"].min()),
        float(rec["margin"].max()) + CALLOUT_MARGIN / 2,
        CALLOUT_MARGIN,
    )
    panel_h = (1 - REC_HEADER - REC_AXES - REC_KEY - REC_VGAP) * h / len(CITIES)
    pad = REC_RIGHT_PAD / (fig.get_figwidth() * fig.dpi)
    panel_w = ((1 - REC_LABEL - REC_HGAP) * w - pad) / len(REC_RUNGS)
    for col, rung in enumerate(REC_RUNGS):
        left = x + REC_LABEL * w + col * (panel_w + REC_HGAP * w)
        fig.text(
            left,
            y + h,
            copy[f"rung_{rung}"],
            fontsize=REC_HEADING_SIZE,
            fontweight="semibold",
            va="top",
        )
        fig.text(
            left,
            y + h - REC_SUB_Y * h,
            copy[f"rung_{rung}_sub"],
            fontsize=SUBHEAD_SIZE,
            color=style.SUBTLE,
            va="top",
        )
        for row, city in enumerate(CITIES):
            bottom = (
                y
                + (REC_AXES + REC_KEY) * h
                + (len(CITIES) - row - 1) * (panel_h + REC_VGAP * h)
            )
            ax = fig.add_axes((left, bottom, panel_w, panel_h))
            panel = rec.loc[rec["city"].eq(city) & rec["rung"].eq(rung)].sort_values(
                "margin"
            )
            _rec_axes(
                ax,
                panel,
                margins,
                y_ticks,
                limits,
                lang,
                label_y=col == 0,
                label_x=row == 1,
            )
            if col == 0:
                fig.text(
                    x,
                    bottom + panel_h / 2,
                    CITY_NAMES[row].replace(" ", "\n")
                    if row == 1
                    else CITY_NAMES[row].replace(" de ", " de\n"),
                    va="center",
                    fontsize=REC_HEADING_SIZE,
                    fontweight="semibold",
                )
    _rec_key(fig, lang, x, y, w, h)
    contrasts = [
        f"{_signed(100 * est, lang, 1)} "
        f"[{_signed(100 * lo, lang, 1)}; {_signed(100 * hi, lang, 1)}]"
        for est, lo, hi in summaries.values()
    ]
    if lang == "en":
        print("REC headline checks:", within, transfer, summaries)
    return copy["rec_alt"].format(
        margin=style.format_percent(CALLOUT_MARGIN, lang, 0),
        levels=_join([f"{level}%" for level in FAN_LEVELS], lang),
        rio_local=contrasts[0],
        rio_transfer=contrasts[1],
        sp_local=contrasts[2],
        sp_transfer=contrasts[3],
    )


def _rec_key(fig: Figure, lang: str, x: float, y: float, w: float, h: float) -> None:
    copy = COPY[lang]
    upper = y + REC_KEY * h * REC_KEY_ROWS[0]
    lower = y + REC_KEY * h * REC_KEY_ROWS[1]
    for left, key_colour, label in (
        (x, style.LGBM, "rec_lgbm"),
        (x + REC_KEY_SERIES[0] * w, style.RIDGE, "rec_ridge"),
    ):
        fig.add_artist(
            Line2D(
                [left, left + REC_KEY_SERIES[1] * w],
                [upper, upper],
                lw=REC_LINE,
                color=key_colour,
                solid_capstyle="round",
                transform=fig.transFigure,
            )
        )
        fig.text(
            left + REC_KEY_SERIES[2] * w,
            upper,
            copy[label],
            va="center",
            fontsize=SUBHEAD_SIZE,
            color=key_colour,
        )
    for strength, height in zip(FAN_STRENGTHS, REC_KEY_BANDS[0], strict=True):
        base = np.array(to_rgb(style.PAPER))
        colour = strength * np.array(to_rgb(style.LGBM)) + (1 - strength) * base
        fig.add_artist(
            Rectangle(
                (x, lower - height * h / 2),
                REC_KEY_BANDS[1] * w,
                height * h,
                transform=fig.transFigure,
                facecolor=colour,
                linewidth=0,
            )
        )
    levels = _join([f"{level}%" for level in FAN_LEVELS], lang)
    fig.text(
        x + REC_KEY_BANDS[2] * w,
        lower,
        copy["rec_levels"].format(levels=levels),
        va="center",
        fontsize=SUBHEAD_SIZE,
        color=style.SUBTLE,
    )
    fig.text(
        x + REC_KEY_NUMBER[0] * w,
        lower,
        "n",
        va="center",
        fontsize=REC_HEADING_SIZE,
        fontfamily=style.TITLE_FONT,
        fontweight="semibold",
    )
    fig.text(
        x + REC_KEY_NUMBER[1] * w,
        lower,
        copy["rec_callout"].format(
            margin=style.format_percent(CALLOUT_MARGIN, lang, 0)
        ),
        va="center",
        fontsize=SUBHEAD_SIZE,
        color=style.SUBTLE,
    )


def _shap_swarm(
    ax: Axes,
    sample: pd.DataFrame,
    family: str,
    row: float,
    direction: int,
    ramp: tuple[str, str, str],
    bin_width: float,
    row_pixels: float,
    rng: np.random.Generator,
) -> None:
    contribution, colour_variable, cuts = FAMILIES[family]
    logs = sample[contribution].to_numpy(dtype=np.float64)
    # Missing review rates belong below the first threshold.
    values = sample[colour_variable].fillna(-np.inf).to_numpy(dtype=np.float64)
    levels = np.searchsorted(cuts, values, side="right")
    shade = np.array(ramp if len(cuts) == 2 else (ramp[0], ramp[-1]))
    bins = np.floor((logs - ax.get_xlim()[0]) / bin_width).astype(int)
    _, counts = np.unique(bins, return_counts=True)
    shuffled = rng.permutation(len(logs))
    by_bin = shuffled[np.argsort(bins[shuffled], kind="stable")]
    stack = np.empty(len(logs), dtype=int)
    stack[by_bin] = np.concatenate([np.arange(count) for count in counts])
    step = min(
        SWARM_STEP * SWARM_PITCH,
        (SWARM_HEIGHT * row_pixels - SWARM_START) / max(1, int(counts.max()) - 1),
    )
    vertical = row + direction * (SWARM_START + step * stack) / row_pixels
    ax.scatter(
        logs[shuffled],
        vertical[shuffled],
        s=SWARM_SIZE,
        c=shade[levels[shuffled]],
        linewidths=SWARM_EDGE,
        edgecolors=style.PAPER,
        zorder=3,
    )


def draw_shap_families(fig: Figure, lang: str, *, framed: bool = True) -> str:
    """Draw city-paired swarms of sampled log contributions; return alt text."""
    copy = COPY[lang]
    sample = pd.read_parquet(RESULTS / "shap_sample.parquet")
    sample_sizes = sample.groupby("city", observed=True).size()
    if sample_sizes.nunique() != 1:
        raise ValueError(f"Unequal city sample sizes: {sample_sizes.to_dict()}")
    size = style.format_number(int(sample_sizes.iloc[0]), lang, 0)
    all_importance = pd.read_csv(RESULTS / "shap_importance.csv")
    importance = all_importance.query(
        "scope == 'family' and model_city == evaluation_city"
    )
    by_family = importance.pivot(
        index="family", columns="model_city", values="estimate"
    )
    order = by_family.mean(axis=1).sort_values(ascending=False).index.tolist()
    log_importance = by_family.reindex(index=order, columns=list(CITIES)).to_numpy(
        dtype=np.float64
    )
    factors = np.exp(log_importance)
    rio, sp = log_importance[order.index("structure")]
    ratio = float(rio / sp)
    if ratio < DOUBLE_RANGE[0]:
        raise ValueError(f"Structure importance ratio below {DOUBLE_RANGE[0]}: {ratio}")
    wording = copy["double" if ratio < DOUBLE_RANGE[1] else "more_than_double"]
    x, y, w, h = _frame(
        fig,
        lang,
        copy["shap_title"].format(ratio=wording),
        copy["shap_subtitle"].format(size=size),
        copy["shap_note"].format(
            size=size, review_cut=style.format_number(REVIEW_CUTS[0], lang, 1)
        ),
        subtitle_width=SHAP_SUBTITLE_WIDTHS[lang],
        draw=framed,
    )
    if not framed:
        # The original title determines the plot box even when it is not drawn.
        # Change only the separate caption, not the published plot geometry.
        caption = fig.dataverso_caption  # type: ignore[attr-defined]
        caption["title"] = copy["shap_web_title"].format(
            rio=style.format_number(float(np.exp(rio)), lang, 2),
            sp=style.format_number(float(np.exp(sp)), lang, 2),
        )
    px, py = fig.get_figwidth() * fig.dpi, fig.get_figheight() * fig.dpi
    left = x + w * SWARM_GUTTER
    bottom = y + h * SWARM_FOOT
    width = w * (1 - SWARM_GUTTER - SWARM_RIGHT)
    height = h * (1 - SWARM_KEY - SWARM_FOOT)
    row_height = height / len(order)
    ax = fig.add_axes((left, bottom, width, height))
    limits = sample[[value[0] for value in FAMILIES.values()]].to_numpy(
        dtype=np.float64
    )
    low, high = float(limits.min()), float(limits.max())
    bin_width = (high - low) / (width * px / SWARM_PITCH - 2 * SWARM_PAD)
    ax.set_xlim(low - SWARM_PAD * bin_width, high + SWARM_PAD * bin_width)
    ax.set_ylim(0, len(order))
    ticks, labels = _log_ticks(*ax.get_xlim(), lang)
    ax.set_xticks(ticks, labels)
    ax.tick_params(
        axis="x",
        length=TICK_LENGTH,
        width=AXIS_WIDTH,
        color=style.AXIS,
        pad=TICK_PAD,
        labelsize=style.TICK_SIZE,
        labelcolor=style.SUBTLE,
    )
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(style.AXIS)
    ax.spines["bottom"].set_linewidth(AXIS_WIDTH)
    ax.set_xlabel(
        copy["shap_x"], fontsize=style.TICK_SIZE, color=style.SUBTLE, labelpad=5
    )
    for tick in ticks:
        ax.axvline(
            tick,
            color=style.INK if tick == 0 else style.RULE,
            lw=SWARM_ZERO if tick == 0 else style.RULE_WIDTH,
            zorder=0,
        )
    key_x = _dot_key(
        fig,
        left,
        y + h,
        copy["shap_rio"],
        CITY_RAMPS[0][2],
        size=KEY_SIZE,
        weight="semibold",
    )
    _dot_key(
        fig,
        key_x + CITY_KEY_GAP / px,
        y + h,
        copy["shap_sp"],
        CITY_RAMPS[1][2],
        size=KEY_SIZE,
        weight="semibold",
    )
    fig.text(
        x + w,
        y + h,
        copy["shap_mean"],
        ha="right",
        va="center",
        fontsize=SUBHEAD_SIZE,
        color=style.SUBTLE,
        parse_math=False,
    )
    rng = np.random.default_rng(SWARM_SEED)
    factor_text = []
    for index, family in enumerate(order):
        row = len(order) - index - 0.5
        centre = bottom + row * row_height
        ax.axhline(row, color=style.RULE, linewidth=style.RULE_WIDTH, zorder=0)
        fig.text(
            x,
            centre + SWARM_NAME_Y * row_height,
            copy[family],
            fontsize=SWARM_NAME_SIZE,
            fontweight="semibold",
            va="center",
        )
        fig.text(
            x,
            centre + SWARM_VAR_Y * row_height,
            copy["shap_colour"].format(variable=copy[f"{family}_variable"]),
            fontsize=SUBHEAD_SIZE,
            color=style.SUBTLE,
            va="center",
        )
        key_x, key_y = x, centre - SWARM_LEVEL_Y * row_height
        labels = copy[f"{family}_levels"].split("|")
        greys = (
            style.LEVEL_GREYS
            if len(labels) == 3
            else (style.LEVEL_GREYS[0], style.LEVEL_GREYS[-1])
        )
        for label, grey in zip(labels, greys, strict=True):
            key_x = _dot_key(
                fig,
                key_x,
                key_y,
                label,
                style.SUBTLE,
                size=SMALL_LABEL,
                key_colour=grey,
            )
            key_x += KEY_INSET / px
        city_factors = []
        for city, ramp, direction, value in zip(
            CITIES, CITY_RAMPS, (1, -1), factors[index], strict=True
        ):
            _shap_swarm(
                ax,
                sample.loc[sample["city"].eq(city)],
                family,
                row,
                direction,
                ramp,
                bin_width,
                row_height * py,
                rng,
            )
            factor = _factor(float(value), lang, 2)
            city_factors.append(factor)
            fig.text(
                x + w,
                centre + direction * row_height * SWARM_FACTOR_OFFSET,
                factor,
                ha="right",
                va="center",
                fontsize=SWARM_FACTOR_SIZE,
                fontweight="semibold",
                color=ramp[2],
            )
        factor_text.append(f"{copy[family]} {city_factors[0]} / {city_factors[1]}")
    if lang == "en":
        print(f"SHAP structure ratio: {ratio:.9f} ({wording}); order: {order}")
        print("SHAP pooled tertiles (observed values):")
        print(
            sample[[value[1] for value in FAMILIES.values()]]
            .quantile([1 / 3, 2 / 3])
            .to_string()
        )
        print(
            "SHAP review tertiles with missing values at zero:",
            sample["reviews_per_month"].fillna(0).quantile([1 / 3, 2 / 3]).tolist(),
        )
        print("SHAP factors (Rio / São Paulo):", "; ".join(factor_text))
    return copy["shap_alt"].format(size=size, factors="; ".join(factor_text))


PT.update(
    {
        "ladder_alt": (
            "Gráfico de pontos quantílicos da razão entre a diária prevista pelo "
            "LightGBM e "
            "a anunciada. No eixo vertical, em escala logarítmica, \u00d71 marca a "
            "diária anunciada. "
            "As colunas mostram anúncio novo, anfitrião novo, bairro novo e outra "
            "cidade, "
            "com Rio de Janeiro em laranja à esquerda e São Paulo em azul à direita. "
            "Cada pilha tem {dots} pontos, com {share} dos anúncios por ponto, e o "
            "contorno "
            "mostra a densidade. Os traços marcam a metade e os 80% centrais; o "
            "círculo "
            "marca a mediana. Na ordem das colunas, o erro percentual absoluto "
            "mediano é "
            "{rio} no Rio e {sp} em São Paulo. Na transferência, a razão mediana é "
            "{rio_transfer} no Rio e {sp_transfer} em São Paulo."
        ),
        "rec_alt": (
            "Quatro painéis com a diferença entre as curvas REC do LightGBM e da "
            "regressão "
            "ridge. Linhas: Rio de Janeiro acima e São Paulo abaixo. Colunas: "
            "anúncio novo "
            "à esquerda e outra cidade à direita. O eixo horizontal mostra a margem "
            "de erro "
            "na diária prevista; o vertical, a diferença por 100 anúncios. A linha é "
            "roxa "
            "quando a diferença favorece o LightGBM e ocre quando favorece a regressão "
            "ridge. As três faixas mostram os intervalos simultâneos de {levels}. O "
            "ponto "
            "e a guia pontilhada marcam {margin}; o número no canto mostra a diferença "
            "arredondada, e a cor identifica o modelo à frente. Nessa margem, as "
            "diferenças "
            "com intervalos de 95% são {rio_local} e {rio_transfer} no Rio, e "
            "{sp_local} e "
            "{sp_transfer} em São Paulo, por anúncio novo e outra cidade, "
            "respectivamente."
        ),
        "shap_alt": (
            "Distribuições de contribuições SHAP por família de variáveis para {size} "
            "anúncios por cidade. No eixo horizontal logarítmico, os pontos mostram "
            "o fator "
            "da diária prevista e \u00d71 marca o valor de base. Na linha de cada "
            "família, "
            "os pontos laranja do Rio ficam acima da linha de base e os azuis de São "
            "Paulo "
            "abaixo. A altura das pilhas é ajustada por linha. Tons mais escuros "
            "indicam "
            "valores maiores da variável indicada à esquerda. À direita, os fatores "
            "correspondentes à contribuição absoluta média em todos os anúncios "
            "(Rio / São Paulo) são {factors}."
        ),
    }
)
EN.update(
    {
        "ladder_alt": (
            "Quantile dotplot of LightGBM's predicted price divided by the listed "
            "price. "
            "The vertical axis is logarithmic, with \u00d71 marking the listed "
            "price. Columns "
            "show new listing, new host, new neighbourhood and other city, with Rio de "
            "Janeiro in orange on the left and São Paulo in blue on the right. Each "
            "stack "
            "has {dots} dots representing {share} of listings each, and the outline "
            "shows "
            "the density. Bars mark the middle half and middle 80%; the circle marks "
            "the "
            "median. Across the columns, median absolute percentage errors are {rio} "
            "in "
            "Rio and {sp} in São Paulo. On transfer, the median ratio is "
            "{rio_transfer} "
            "in Rio and {sp_transfer} in São Paulo."
        ),
        "rec_alt": (
            "Four panels show the difference between the LightGBM and ridge "
            "regression REC "
            "curves. Rows show Rio de Janeiro above and São Paulo below. Columns "
            "show new "
            "listing on the left and other city on the right. The horizontal axis is "
            "the "
            "error margin on the predicted price; the vertical axis is the "
            "difference per "
            "100 listings. The line is purple where LightGBM leads and ochre where "
            "ridge "
            "leads. The bands show {levels} simultaneous intervals. The dot and dotted "
            "guide mark {margin}; the number in the corner gives the rounded "
            "difference, and its colour identifies the leading model. At this "
            "margin, the differences "
            "with 95% intervals are {rio_local} and {rio_transfer} in Rio, and "
            "{sp_local} "
            "and {sp_transfer} in São Paulo, for new listing and other city, "
            "respectively."
        ),
        "shap_alt": (
            "Distributions of SHAP contributions by family for {size} listings per "
            "city. "
            "Dots show the predicted-price factor on the log horizontal axis, with "
            "\u00d71 "
            "marking the base value. Within each family row, orange Rio dots stack "
            "above "
            "the baseline and blue São Paulo dots below. Stack heights are adjusted "
            "within rows. Darker dots indicate higher values of the variable listed at "
            "left. The right column gives factors for the mean absolute contribution "
            "over all listings (Rio / São Paulo): {factors}."
        ),
    }
)


def write_web() -> None:
    """Write the website's figures: each plot without its frame, and its caption.

    The SVGs go in ``web/`` as ``<stem>_<lang>.svg``; ``web/figures.json`` records
    each figure's title, subtitle, source and alt text in both languages. The
    edition's own text (finding, limitation, tab labels) is in ``web/edition.json``,
    which is written by hand.
    """
    style.register_fonts()
    WEB.mkdir(exist_ok=True)
    records = {}
    with mpl.rc_context(style.RC_PARAMS):
        for stem, draw in zip(
            STEMS, (draw_rec_difference, draw_ladder, draw_shap_families), strict=True
        ):
            record: dict[str, dict[str, str]] = {
                "title": {},
                "subtitle": {},
                "source": {},
                "alt": {},
            }
            for lang in COPY:
                fig = Figure(figsize=style.SOCIAL_SIZE, dpi=style.SOCIAL_DPI)
                FigureCanvasAgg(fig)
                record["alt"][lang] = draw(fig, lang, framed=False)
                for field, text in fig.dataverso_caption.items():  # type: ignore[attr-defined]
                    record[field][lang] = text
                style.save_web(fig, WEB / f"{stem}_{lang}.svg", stem)
            records[stem] = record
    (WEB / "figures.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    """Render both language editions and write their data-driven alternative text."""
    style.register_fonts()
    FIGURES.mkdir(exist_ok=True)
    with mpl.rc_context(style.RC_PARAMS):
        for stem, draw in zip(
            STEMS, (draw_rec_difference, draw_ladder, draw_shap_families), strict=True
        ):
            alt = []
            for lang in COPY:
                fig = Figure(figsize=style.SOCIAL_SIZE, dpi=style.SOCIAL_DPI)
                FigureCanvasAgg(fig)
                alt.append(draw(fig, lang))
                fig.savefig(FIGURES / f"{stem}_{lang}.png")
            (FIGURES / f"{stem}_alt.md").write_text(
                f"## Português (Brasil)\n\n{alt[0]}\n\n## English\n\n{alt[1]}\n",
                encoding="utf-8",
            )


if __name__ == "__main__":
    if sys.argv[1:] == ["--web"]:
        write_web()
    else:
        main()
