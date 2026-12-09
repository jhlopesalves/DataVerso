# Airbnb nightly prices in Rio de Janeiro and São Paulo

How accurately can we predict a nightly price when a listing, a host, a
neighbourhood or a city is new to the model? This project prepares the listing
snapshots for that comparison.

## Data

[Inside Airbnb](https://insideairbnb.com/get-the-data/) supplied the detailed
listings and neighbourhood boundaries. The snapshots are from 22 September
2026 for Rio de Janeiro and 14 September 2026 for São Paulo. Credit for the
source data goes to Inside Airbnb under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/).
The processed listings were typed and filtered and the amenity names were
normalised. The boundary files are copies of the originals.

The population comprises listings with a positive recorded price, a minimum stay
of at most 90 nights, coordinates and a neighbourhood. The filter treats a
missing price as inactive. The 90-night limit follows the definition of
*locação para temporada* in
[Lei 8.245/1991, art. 48](https://www.planalto.gov.br/ccivil_03/leis/l8245.htm#art48).
When the listing's minimum stay is missing, the build uses
`minimum_nights_avg_ntm`, the average minimum stay in the calendar over the next
365 days, as defined in the [Inside Airbnb data dictionary][dictionary].
The [Inside Airbnb data dictionary][dictionary]
specifies local currency and identifies the dollar sign as an export artefact.
Nightly amounts in both cities are in Brazilian reais (BRL).

[dictionary]: https://docs.google.com/spreadsheets/d/1iWCNJcSutYqpULSQHlNyGInUvHg2BoUGoNRIGa6Szc4/edit?usp=sharing

## Reproduce locally

Run from this directory. Collection discovers the latest snapshot listed for
each city and reuses verified downloads. The build uses the files recorded in
`data/raw/retrieval.json`.

```sh
uv sync --locked
uv run --locked python collect.py rio-de-janeiro são-paulo
uv run --locked python build.py
```
