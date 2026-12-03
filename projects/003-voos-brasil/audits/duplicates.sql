-- Exact equality uses the 12 parsed CSV fields, with original timestamp text.
-- The candidate key and timestamp conflict flags use parsed datetime values.
CREATE TEMP VIEW audit_records AS
SELECT *,
       struct_pack(
           airline := airline,
           flight_number := flight_number,
           di_code := di_code,
           line_type := line_type,
           origin := origin,
           destination := destination,
           scheduled_departure := source_scheduled_departure,
           actual_departure := source_actual_departure,
           scheduled_arrival := source_scheduled_arrival,
           actual_arrival := source_actual_arrival,
           status := status,
           justification_code := justification_code
       ) AS parsed_record
FROM flights;

CREATE TEMP TABLE exact_groups AS
WITH repeated AS (
    SELECT parsed_record
    FROM audit_records
    GROUP BY parsed_record
    HAVING count(*) > 1
), per_file AS (
    SELECT parsed_record, source_file, count(*) AS observations
    FROM audit_records
    INNER JOIN repeated USING (parsed_record)
    GROUP BY parsed_record, source_file
)
SELECT parsed_record,
       sum(observations)::BIGINT AS observations,
       count(*) AS source_files,
       list(struct_pack(source_file := source_file, observations := observations)
            ORDER BY source_file) AS file_counts
FROM per_file
GROUP BY parsed_record;

CREATE TEMP VIEW exact_summary AS
WITH scopes AS (
    SELECT 1 AS scope_order, 'All exact groups' AS scope
    UNION ALL
    SELECT 2, 'Across source files'
)
SELECT scope, count(g.observations) AS duplicate_groups,
       coalesce(sum(g.observations), 0)::BIGINT AS observations,
       coalesce(sum(g.observations - 1), 0)::BIGINT AS excess_observations
FROM scopes AS s
LEFT JOIN exact_groups AS g ON s.scope_order = 1 OR g.source_files > 1
GROUP BY s.scope_order, s.scope
ORDER BY s.scope_order;

CREATE TEMP VIEW exact_multiplicity AS
SELECT observations AS multiplicity, count(*) AS duplicate_groups
FROM exact_groups
GROUP BY multiplicity
ORDER BY multiplicity;

-- A record repeated in two files can contribute a group to both files here.
CREATE TEMP VIEW exact_within_file AS
SELECT entry.source_file AS source_file, count(*) AS duplicate_groups,
       sum(entry.observations)::BIGINT AS observations,
       sum(entry.observations - 1)::BIGINT AS excess_observations
FROM exact_groups
CROSS JOIN unnest(file_counts) AS copies(entry)
WHERE entry.observations > 1
GROUP BY entry.source_file
ORDER BY source_file;

CREATE TEMP VIEW exact_examples AS
SELECT unnest(parsed_record), observations, file_counts
FROM exact_groups
ORDER BY observations DESC, source_files DESC, parsed_record
LIMIT 3;

-- Identifiers empty after trimming spaces count as incomplete. Other values
-- are grouped as recorded, including their case, whitespace and leading zeros.
CREATE TEMP VIEW key_fields AS
SELECT *,
       nullif(trim(airline), '') IS NULL AS missing_airline,
       nullif(trim(flight_number), '') IS NULL AS missing_flight_number,
       nullif(trim(origin), '') IS NULL AS missing_origin,
       nullif(trim(destination), '') IS NULL AS missing_destination,
       scheduled_departure IS NULL AS missing_scheduled_departure
FROM audit_records;

CREATE TEMP VIEW keyed_records AS
SELECT *,
       NOT (missing_airline OR missing_flight_number OR missing_origin
            OR missing_destination OR missing_scheduled_departure) AS complete_key
FROM key_fields;

CREATE TEMP VIEW candidate_key_coverage AS
SELECT count(*) AS observations,
       count(*) FILTER (WHERE NOT complete_key) AS incomplete_keys,
       count(*) FILTER (WHERE missing_airline) AS missing_airline,
       count(*) FILTER (WHERE missing_flight_number) AS missing_flight_number,
       count(*) FILTER (WHERE missing_origin) AS missing_origin,
       count(*) FILTER (WHERE missing_destination) AS missing_destination,
       count(*) FILTER (WHERE missing_scheduled_departure) AS missing_scheduled_departure
FROM keyed_records;

CREATE TEMP TABLE repeated_records AS
WITH repeated_keys AS (
    SELECT airline, flight_number, origin, destination, scheduled_departure
    FROM keyed_records
    WHERE complete_key
    GROUP BY ALL
    HAVING count(*) > 1
)
SELECT r.*
FROM audit_records AS r
INNER JOIN repeated_keys
    USING (airline, flight_number, origin, destination, scheduled_departure);

-- Wrapping a value in a struct makes NULL a countable distinct alternative.
CREATE TEMP TABLE candidate_groups AS
WITH differences AS (
    SELECT airline, flight_number, origin, destination, scheduled_departure,
           count(*) AS observations,
           count(DISTINCT parsed_record) AS parsed_variants,
           count(DISTINCT struct_pack(v := actual_departure)) > 1 AS actual_departure_conflict,
           count(DISTINCT struct_pack(v := scheduled_arrival)) > 1 AS scheduled_arrival_conflict,
           count(DISTINCT struct_pack(v := actual_arrival)) > 1 AS actual_arrival_conflict,
           count(DISTINCT struct_pack(v := status)) > 1 AS status_conflict,
           count(DISTINCT struct_pack(v := di_code)) > 1 AS di_code_conflict,
           count(DISTINCT struct_pack(v := line_type)) > 1 AS line_type_conflict,
           count(DISTINCT struct_pack(v := justification_code)) > 1 AS justification_conflict
    FROM repeated_records
    GROUP BY airline, flight_number, origin, destination, scheduled_departure
)
SELECT *,
       CASE
           WHEN actual_departure_conflict OR scheduled_arrival_conflict
               OR actual_arrival_conflict OR status_conflict OR di_code_conflict
               OR line_type_conflict OR justification_conflict THEN 1
           WHEN parsed_variants > 1 THEN 2
           ELSE 3
       END AS category
FROM differences;

CREATE TEMP VIEW candidate_summary AS
WITH categories(category, description) AS (
    VALUES (1, 'Conflicting values'),
           (2, 'Timestamp text variants only'),
           (3, 'Identical parsed records')
)
SELECT description, count(g.observations) AS duplicate_groups,
       coalesce(sum(g.observations), 0)::BIGINT AS observations,
       coalesce(sum(g.observations - 1), 0)::BIGINT AS excess_observations
FROM categories AS c
LEFT JOIN candidate_groups AS g USING (category)
GROUP BY c.category, description
ORDER BY c.category;

-- A repeated key may contribute to several columns in this table.
CREATE TEMP VIEW candidate_conflicts AS
SELECT count(*) FILTER (WHERE actual_departure_conflict) AS actual_departure,
       count(*) FILTER (WHERE scheduled_arrival_conflict) AS scheduled_arrival,
       count(*) FILTER (WHERE actual_arrival_conflict) AS actual_arrival,
       count(*) FILTER (WHERE status_conflict) AS status,
       count(*) FILTER (WHERE di_code_conflict) AS di_code,
       count(*) FILTER (WHERE line_type_conflict) AS line_type,
       count(*) FILTER (WHERE justification_conflict) AS justification_code
FROM candidate_groups;

CREATE TEMP VIEW candidate_examples AS
WITH ranked_keys AS (
    SELECT *, row_number() OVER (
        PARTITION BY actual_departure_conflict, scheduled_arrival_conflict,
                     actual_arrival_conflict, status_conflict, di_code_conflict,
                     line_type_conflict, justification_conflict
        ORDER BY parsed_variants DESC, observations DESC,
                 airline, flight_number, origin, destination, scheduled_departure
    ) AS within_pattern_rank
    FROM candidate_groups
    WHERE category = 1
), sample_keys AS (
    SELECT airline, flight_number, origin, destination, scheduled_departure
    FROM ranked_keys
    ORDER BY within_pattern_rank, parsed_variants DESC, observations DESC,
             airline, flight_number, origin, destination, scheduled_departure
    LIMIT 3
),
variants AS (
    SELECT r.airline, r.flight_number, r.origin, r.destination, r.scheduled_departure,
           r.parsed_record, count(*) AS observations,
           list(DISTINCT r.source_file ORDER BY r.source_file) AS source_files
    FROM repeated_records AS r
    INNER JOIN sample_keys
        USING (airline, flight_number, origin, destination, scheduled_departure)
    GROUP BY r.airline, r.flight_number, r.origin, r.destination,
             r.scheduled_departure, r.parsed_record
    QUALIFY row_number() OVER (
        PARTITION BY r.airline, r.flight_number, r.origin, r.destination, r.scheduled_departure
        ORDER BY r.parsed_record
    ) <= 4
)
SELECT unnest(parsed_record), observations, source_files
FROM variants
ORDER BY airline, flight_number, origin, destination, scheduled_departure, parsed_record;
