"""DataVerso house style for the bilingual departure clock, adapted from 002."""

from pathlib import Path

from matplotlib import RcParams, font_manager
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

FONT_DIR = Path(__file__).resolve().parents[2] / "fonts"
SIGNATURE = "github.com/jhlopesalves/DataVerso"

PAPER = "#fbfaf7"
INK = "#1f1f1f"
SUBTLE = "#4a4a48"
MUTED = "#6b6b6b"
AXIS = "#8f8b83"
RULE = "#dcd8cf"
ACCENT = "#0f766e"
ON_TIME = "#0a4a44"  # Departures early or on time (delay <= 0 min).
WITHIN_THRESHOLD = "#0f766e"  # Departures over 0 and up to 15 min late.
MODERATE_LATE = "#d9661a"  # Departures over 15 and up to 60 min late.
SEVERE_LATE = "#f0b17a"  # Departures more than 60 min late.
LATE = "#b45309"  # Observed late-share series and extreme-hour labels.

SOCIAL_SIZE = (7.2, 9.0)
SOCIAL_DPI = 200

TITLE_FONT = "IBM Plex Serif"
TEXT_FONT = "IBM Plex Sans"
REQUIRED_FACES = (
    (TEXT_FONT, "regular"),
    (TEXT_FONT, "medium"),
    (TEXT_FONT, "semibold"),
    (TITLE_FONT, "semibold"),
)
TITLE_SIZE, TITLE_SPACING = 20.0, 1.15
SUBTITLE_SIZE, SUBTITLE_SPACING = 11.0, 1.4
NOTE_SIZE, NOTE_SPACING = 7.5, 1.45
TICK_SIZE = 9.0

# Framing measurements in points, independent of export DPI.
MARGIN = 26.0
ACCENT_BAR_WIDTH, ACCENT_BAR_HEIGHT = 34.0, 3.0
ACCENT_BAR_GAP = 12.0
TITLE_GAP = 7.0
HEADER_GAP = 18.0
FOOTER_GAP = 18.0
FOOTER_RULE_GAP = 7.0
FOOTER_BOTTOM = MARGIN - 4.0
RULE_WIDTH = 0.8

RC_PARAMS = RcParams(
    {
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "figure.dpi": SOCIAL_DPI,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "font.family": TEXT_FONT,
        "text.color": INK,
        "savefig.dpi": "figure",
        "savefig.bbox": "standard",
    }
)


def register_fonts() -> None:
    """Register the bundled IBM Plex fonts and verify that all four faces resolve."""
    paths = set(FONT_DIR.glob("*.ttf"))
    for path in sorted(paths):
        font_manager.fontManager.addfont(path)
    resolved = {
        Path(
            font_manager.findfont(
                FontProperties(family=family, weight=weight), fallback_to_default=False
            )
        )
        for family, weight in REQUIRED_FACES
    }
    if len(resolved) != len(REQUIRED_FACES) or not resolved <= paths:
        raise FileNotFoundError(f"Expected four distinct IBM Plex faces in {FONT_DIR}.")


def _text_height(text: str, size: float, spacing: float) -> float:
    """Reserve one line box per explicit line break and the final line."""
    return (text.count("\n") + 1) * size * spacing


def frame(
    fig: Figure, *, title: str, subtitle: str, source: str, note: str
) -> tuple[float, float, float, float]:
    """Draw the header and footer and return the central plot rectangle.

    Returns
    -------
    tuple of float
        Left, bottom, width and height in figure coordinates.
    """
    width = fig.get_figwidth() * 72
    height = fig.get_figheight() * 72
    left = MARGIN / width
    right = 1 - left
    y = height - MARGIN
    fig.add_artist(
        Rectangle(
            (left, (y - ACCENT_BAR_HEIGHT) / height),
            ACCENT_BAR_WIDTH / width,
            ACCENT_BAR_HEIGHT / height,
            transform=fig.transFigure,
            color=ACCENT,
            linewidth=0,
        )
    )
    y -= ACCENT_BAR_HEIGHT + ACCENT_BAR_GAP
    fig.text(
        left,
        y / height,
        title,
        va="top",
        fontfamily=TITLE_FONT,
        fontsize=TITLE_SIZE,
        fontweight="semibold",
        linespacing=TITLE_SPACING,
        parse_math=False,
    )
    y -= _text_height(title, TITLE_SIZE, TITLE_SPACING) + TITLE_GAP
    fig.text(
        left,
        y / height,
        subtitle,
        va="top",
        fontsize=SUBTITLE_SIZE,
        color=SUBTLE,
        linespacing=SUBTITLE_SPACING,
        parse_math=False,
    )
    plot_top = y - _text_height(subtitle, SUBTITLE_SIZE, SUBTITLE_SPACING) - HEADER_GAP

    footer = f"{source}\n{note}"
    footer_top = FOOTER_BOTTOM + _text_height(footer, NOTE_SIZE, NOTE_SPACING)
    fig.text(
        left,
        FOOTER_BOTTOM / height,
        footer,
        va="bottom",
        fontsize=NOTE_SIZE,
        color=MUTED,
        linespacing=NOTE_SPACING,
        parse_math=False,
    )
    fig.text(
        right,
        footer_top / height,
        SIGNATURE,
        ha="right",
        va="top",
        fontsize=NOTE_SIZE,
        fontweight="semibold",
        color=MUTED,
    )
    rule = (footer_top + FOOTER_RULE_GAP) / height
    fig.add_artist(
        Line2D(
            [left, right],
            [rule, rule],
            transform=fig.transFigure,
            color=RULE,
            linewidth=RULE_WIDTH,
        )
    )
    plot_bottom = footer_top + FOOTER_RULE_GAP + FOOTER_GAP
    return left, plot_bottom / height, right - left, (plot_top - plot_bottom) / height


def format_number(value: float, lang: str, decimals: int) -> str:
    """Write a number with the decimal and thousands separators of ``lang``."""
    rounded = round(float(value), decimals)
    # Reset signed zero so that small negative values do not display as “-0”.
    text = f"{rounded or 0.0:,.{decimals}f}"
    return text.translate(str.maketrans(",.", ".,")) if lang == "pt" else text


def format_percent(share: float, lang: str, decimals: int) -> str:
    """Write a proportion as a localised percentage with no preceding space."""
    return f"{format_number(100 * share, lang, decimals)}%"
