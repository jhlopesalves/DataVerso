"""Build shared structural, host, review, availability and amenity features."""

import json
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.neighbors import BallTree  # type: ignore[import-untyped]

from analysis.study import KEYS, PROCESSED_DIR

# Keep features common in either city, including features specific to one city.
MIN_SHARE = 0.01
# Inside Airbnb locates listings within 150 m of their real address. A 1 km
# radius is well above that perturbation. https://insideairbnb.com/data-assumptions/
NEARBY_RADIUS_KM = 1.0
MEAN_EARTH_RADIUS_KM = 6371.0088
AMENITY_DETAILS = re.compile(r"(?::\s|\s[-\u2013](?:\s|$)).*$")
CATEGORICAL = ("room_type", "property_type", "bathroom_kind")
SCORES = (
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
)
FEATURE_FAMILIES = {
    "structure": (
        *CATEGORICAL,
        "accommodates",
        "bedrooms",
        "beds",
        "bathrooms",
        "minimum_stay",
    ),
    "host": ("host_is_superhost", "calculated_host_listings_count"),
    "reviews": (
        "number_of_reviews",
        "number_of_reviews_ltm",
        "reviews_per_month",
        *SCORES,
        "days_since_first_review",
        "days_since_last_review",
    ),
    "availability": ("availability_30", "availability_365"),
    "nearby listings": ("nearby_listings",),
}
LOG_COUNTS = (
    "calculated_host_listings_count",
    "number_of_reviews",
    "number_of_reviews_ltm",
)
COORDINATES = ["latitude", "longitude"]


@dataclass(frozen=True)
class PreparedData:
    """Aligned listing metadata, predictors and audit tables."""

    listings: pd.DataFrame
    predictors: pd.DataFrame
    feature_table: pd.DataFrame
    amenity_table: pd.DataFrame


def cut_amenity(name: str) -> str:
    """Remove publisher detail after a colon, hyphen or en dash delimiter."""
    return AMENITY_DETAILS.sub("", name, count=1)


def word_suffixes(name: str) -> Iterable[str]:
    """Yield proper word suffixes from shortest to longest."""
    words = name.split()
    for start in range(len(words) - 1, 0, -1):
        yield " ".join(words[start:])


def choose_family(
    name: str, memberships: dict[str, set[int]]
) -> tuple[str, str | None]:
    """Find a disjoint generic suffix and the shortest suffix blocked by overlap.

    A listing index is unique across both cities. No recursive folding is used:
    a suffix may be disjoint from a variant even if a later suffix co-occurs.
    """
    refused = None
    for suffix in word_suffixes(name):
        if suffix not in memberships:
            continue
        if memberships[name].isdisjoint(memberships[suffix]):
            return suffix, refused
        if refused is None:
            refused = suffix
    return name, refused


def build_amenities(
    listings: pd.DataFrame, amenities: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return binary family flags and the cut-name decisions and denominators."""
    index = pd.MultiIndex.from_frame(listings[KEYS])
    rows = index.get_indexer(pd.MultiIndex.from_frame(amenities[KEYS]))
    if np.any(rows < 0):
        raise ValueError(
            "Amenity rows refer to listings outside the retained population"
        )
    cuts = {name: cut_amenity(name) for name in amenities["amenity"].unique()}
    pairs = pd.DataFrame({"cut_name": amenities["amenity"].map(cuts), "row": rows})
    members: dict[str, set[int]] = {
        str(name): set(group) for name, group in pairs.groupby("cut_name")["row"]
    }
    families: dict[str, set[int]] = defaultdict(set)
    decisions = {}
    for name, membership in members.items():
        family, refused = choose_family(name, members)
        families[family].update(membership)
        decisions[name] = (family, refused)

    city_codes, cities = pd.factorize(listings["city"], sort=True)
    city_sizes = np.bincount(city_codes)
    city_labels = [str(city) for city in cities]

    def city_counts(membership: set[int]) -> NDArray[np.int64]:
        return np.bincount(
            city_codes[np.fromiter(membership, dtype=np.intp)],
            minlength=len(cities),
        )

    shares = {
        family: city_counts(rows) / city_sizes for family, rows in families.items()
    }
    kept = sorted(name for name, share in shares.items() if (share >= MIN_SHARE).any())
    # Ordinals keep LightGBM feature names free of JSON punctuation. The explicit
    # name-to-family mapping is in both audit tables.
    columns = {
        name: f"amenity_{number:03d}" for number, name in enumerate(kept, start=1)
    }
    flags = {}
    for name, column in columns.items():
        values = np.zeros(len(listings), dtype=np.uint8)
        values[np.fromiter(families[name], dtype=np.intp)] = 1
        flags[column] = values

    records = []
    for name, (family, refused) in decisions.items():
        membership = members[name]
        overlap = len(membership & members[family])
        refused_overlap = len(membership & members[refused]) if refused else None
        records.append(
            {
                "cut_name": name,
                "family": family,
                "folded": name != family,
                "cooccurrence_share": overlap / len(membership),
                "refused_suffix": refused,
                "refused_cooccurrence_share": (
                    refused_overlap / len(membership)
                    if refused_overlap is not None
                    else None
                ),
                "refused_share_all_listings": (
                    refused_overlap / len(listings)
                    if refused_overlap is not None
                    else None
                ),
                "kept": family in columns,
                "feature": columns.get(family),
                **dict(
                    zip(
                        (f"listings_{city}" for city in city_labels),
                        city_counts(membership),
                        strict=True,
                    )
                ),
                **dict(
                    zip(
                        (f"family_share_{city}" for city in city_labels),
                        shares[family],
                        strict=True,
                    )
                ),
            }
        )
    return pd.DataFrame(flags, index=listings.index), pd.DataFrame(records)


def nearby_listings(listings: pd.DataFrame, radius_km: float) -> pd.Series[float]:
    """Count other retained listings in the same city within a great-circle radius."""
    counts = pd.Series(0.0, index=listings.index)
    for _, rows in listings.groupby("city"):
        coordinates = np.radians(rows[COORDINATES].to_numpy(dtype=np.float64))
        tree = BallTree(coordinates, metric="haversine")
        including_self = tree.query_radius(
            coordinates, r=radius_km / MEAN_EARTH_RADIUS_KM, count_only=True
        )
        counts.loc[rows.index] = np.log1p(including_self - 1)
    return counts


def _categorical(values: pd.Series[str], cities: pd.Series[str]) -> pd.Series:
    """Use a common vocabulary selected by the maximum within-city share."""
    shares = pd.crosstab(cities, values).div(cities.value_counts(), axis="index")
    levels = sorted(str(level) for level in shares.columns[(shares >= MIN_SHARE).any()])
    levels = [level for level in levels if level != "other"]
    pooled = values.mask(values.notna() & ~values.isin(levels), "other")
    return pooled.astype(pd.CategoricalDtype([*levels, "other"]))


def feature_summary(
    predictors: pd.DataFrame, cities: pd.Series[str], amenities: pd.DataFrame
) -> pd.DataFrame:
    """Summarise each predictor on its fitted scale, including share by level."""
    ordinary = {
        feature: family
        for family, features in FEATURE_FAMILIES.items()
        for feature in features
    }
    labels = (
        amenities.loc[amenities["kept"], ["feature", "family"]]
        .drop_duplicates()
        .set_index("feature")["family"]
        .to_dict()
    )
    records = []
    for column in predictors:
        feature = str(column)
        if feature in CATEGORICAL:
            kind = "categorical"
        elif feature in labels or feature == "host_is_superhost":
            kind = "binary"
        else:
            kind = "numeric"
        record = {
            "feature": feature,
            "family": ordinary.get(feature, "amenity"),
            "type": kind,
            "amenity_family": labels.get(feature),
        }
        for city, sample in predictors[feature].groupby(cities, sort=True):
            record[f"missing_share_{city}"] = float(sample.isna().mean())
            record[f"mean_{city}"] = None
            record[f"level_shares_{city}"] = None
            if kind == "categorical":
                shares = sample.value_counts(sort=False) / len(sample)
                record[f"level_shares_{city}"] = json.dumps(
                    shares.to_dict(), ensure_ascii=False
                )
            else:
                record[f"mean_{city}"] = float(sample.mean())
        records.append(record)
    return pd.DataFrame(records)


def prepare_data(radius_km: float = NEARBY_RADIUS_KM) -> PreparedData:
    """Read committed build outputs and construct one shared cross-city feature set."""
    listings = pd.read_parquet(PROCESSED_DIR / "listings.parquet")
    listings["log_price"] = np.log(listings["price_brl"].astype("float64"))
    amenities = pd.read_parquet(PROCESSED_DIR / "amenities.parquet")
    amenity_flags, amenity_table = build_amenities(listings, amenities)

    columns: dict[str, pd.Series | NDArray[np.float64]] = {}
    no_reviews = listings["number_of_reviews"].eq(0)
    for names in FEATURE_FAMILIES.values():
        for name in names:
            if name in CATEGORICAL:
                values = listings[name]
                if name == "bathroom_kind":
                    values = values.fillna("missing")
                columns[name] = _categorical(values, listings["city"])
            elif name in LOG_COUNTS:
                columns[name] = np.log1p(listings[name].astype("float64"))
            elif name.startswith("days_since_"):
                since = pd.to_datetime(listings[name.removeprefix("days_since_")])
                days = (pd.to_datetime(listings["snapshot_date"]) - since).dt.days
                columns[name] = days.mask(no_reviews).astype("float64")
            elif name == "nearby_listings":
                columns[name] = nearby_listings(listings, radius_km)
            else:
                values = listings[name].astype("float64")
                if name in (*SCORES, "reviews_per_month"):
                    values = values.mask(no_reviews)
                columns[name] = values
    predictors = pd.concat([pd.DataFrame(columns), amenity_flags], axis="columns")
    table = feature_summary(predictors, listings["city"], amenity_table)
    for coordinate in COORDINATES:
        record: dict[str, object] = {
            "feature": coordinate,
            "family": "coordinates",
            "type": "numeric",
        }
        for city, sample in listings[coordinate].groupby(listings["city"], sort=True):
            record[f"missing_share_{city}"] = float(sample.isna().mean())
            record[f"mean_{city}"] = float(sample.mean())
        table = pd.concat([table, pd.DataFrame([record])], ignore_index=True)
    return PreparedData(listings, predictors, table, amenity_table)
