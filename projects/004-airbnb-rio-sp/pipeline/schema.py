"""Source and processed schemas for the listing snapshots."""

from typing import Final

TEXT_COLUMNS = [
    "id",
    "host_id",
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]
COUNT_COLUMNS = [
    "calculated_host_listings_count",
    "accommodates",
    "bedrooms",
    "beds",
    "minimum_nights",
    "maximum_nights",
    "availability_30",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
]
SCORE_COLUMNS = [
    "review_scores_rating",
    "review_scores_accuracy",
    "review_scores_cleanliness",
    "review_scores_checkin",
    "review_scores_communication",
    "review_scores_location",
    "review_scores_value",
]
FLOAT_COLUMNS = [
    "latitude",
    "longitude",
    "minimum_nights_avg_ntm",
    "reviews_per_month",
    *SCORE_COLUMNS,
]
DATE_COLUMNS = ["first_review", "last_review", "last_scraped"]
DATE_DTYPE: Final = "date32[pyarrow]"

REQUIRED_COLUMNS = [
    *TEXT_COLUMNS,
    *COUNT_COLUMNS,
    *FLOAT_COLUMNS,
    *DATE_COLUMNS,
    "host_is_superhost",
    "bathrooms_text",
    "amenities",
    "price",
]

OUTPUT_COLUMNS = [
    "city",
    "snapshot_date",
    "last_scraped",
    "listing_id",
    "host_id",
    "host_is_superhost",
    "calculated_host_listings_count",
    "latitude",
    "longitude",
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "bathroom_kind",
    "price_brl",
    "minimum_nights",
    "minimum_nights_avg_ntm",
    "minimum_stay",
    "minimum_stay_source",
    "maximum_nights",
    "availability_30",
    "availability_365",
    "number_of_reviews",
    "number_of_reviews_ltm",
    "first_review",
    "last_review",
    "reviews_per_month",
    *SCORE_COLUMNS,
]
