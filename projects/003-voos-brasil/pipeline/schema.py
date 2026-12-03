"""Source and analytical schemas for the ANAC VRA build."""

# ANAC's source column names, in file order, mapped to their analytical names.
COLUMNS = {
    "ICAO Empresa Aérea": "airline",
    "Número Voo": "flight_number",
    "Código Autorização (DI)": "di_code",
    "Código Tipo Linha": "line_type",
    "ICAO Aeródromo Origem": "origin",
    "ICAO Aeródromo Destino": "destination",
    "Partida Prevista": "scheduled_departure",
    "Partida Real": "actual_departure",
    "Chegada Prevista": "scheduled_arrival",
    "Chegada Real": "actual_arrival",
    "Situação Voo": "status",
    "Código Justificativa": "justification_code",
}

TIME_COLUMNS = [
    "scheduled_departure",
    "actual_departure",
    "scheduled_arrival",
    "actual_arrival",
]

# Shared fields identifying a flight and preserving its original timestamps.
AUDIT_COLUMNS = [
    "airline",
    "flight_number",
    "origin",
    "destination",
    *TIME_COLUMNS,
    "source_file",
]

# Analytical output schema, preserving the established column order.
OUTPUT_COLUMNS = [
    "airline",
    "flight_number",
    "origin",
    "destination",
    *TIME_COLUMNS,
    "delay_minutes",
    "recorded_delay_minutes",
    "date_corrected",
    "source_file",
]
