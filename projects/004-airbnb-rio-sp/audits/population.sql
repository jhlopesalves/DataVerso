-- Reconstruct cumulative eligibility directly from the detailed listings CSV.
CREATE OR REPLACE TEMP VIEW eligibility AS
SELECT id, amenities,
       CAST(replace(replace(nullif(strip_text(price), ''), '$', ''), ',', '')
            AS DOUBLE) > 0 AS positive_price,
       nullif(strip_text(minimum_nights), '') IS NULL AS uses_calendar,
       coalesce(
           CAST(nullif(strip_text(minimum_nights), '') AS DOUBLE),
           CAST(nullif(strip_text(minimum_nights_avg_ntm), '') AS DOUBLE)
       ) AS minimum_stay,
       minimum_stay <= 90 AS short_stay,
       nullif(strip_text(latitude), '') IS NOT NULL
           AND nullif(strip_text(longitude), '') IS NOT NULL
           AND nullif(strip_text(neighbourhood_cleansed), '') IS NOT NULL AS located
FROM raw_listings;

CREATE OR REPLACE TEMP VIEW population_steps AS
SELECT count(*) AS raw_listings,
       count(*) FILTER (WHERE positive_price) AS positive_price,
       count(*) FILTER (WHERE positive_price AND minimum_stay IS NOT NULL) AS known_stay,
       count(*) FILTER (WHERE positive_price AND short_stay) AS short_stay,
       count(*) FILTER (WHERE positive_price AND short_stay AND located) AS located,
       count(*) FILTER (WHERE positive_price AND short_stay AND located AND uses_calendar)
           AS calendar_fallbacks
FROM eligibility;

CREATE OR REPLACE TEMP VIEW amenity_counts AS
WITH eligible_names AS (
    SELECT id, unnest(CAST(CAST(nullif(strip_text(amenities), '') AS JSON)
                           AS VARCHAR[])) AS raw_name
    FROM eligibility
    WHERE positive_price AND short_stay AND located
), normalised_names AS (
    SELECT id, fold_case(collapse_whitespace(nfc_normalize(raw_name))) AS name
    FROM eligible_names
)
SELECT count(DISTINCT (id, name)) AS pairs, count(DISTINCT name) AS names
FROM normalised_names;
