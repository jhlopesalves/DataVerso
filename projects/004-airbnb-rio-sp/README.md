# Airbnb nightly prices in Rio de Janeiro and São Paulo

How accurately can we predict the nightly asking price of a new listing, and what happens when the model has never seen its host, neighbourhood or city?

![Erro percentual mediano e distribuição das razões entre a diária prevista pelo LightGBM e a anunciada, por cidade e desenho de validação.](figures/01_ladder_pt.png)

[English figure](figures/01_ladder_en.png) · [Descrição / alt text](figures/01_ladder_alt.md)

![Diferença entre as curvas REC do LightGBM e da regressão ridge, com intervalos simultâneos, para anúncios novos e transferência entre cidades.](figures/02_rec_difference_pt.png)

[English figure](figures/02_rec_difference_en.png) · [Descrição / alt text](figures/02_rec_difference_alt.md)

![Distribuições das contribuições SHAP por família de variáveis, com a contribuição absoluta média em cada cidade.](figures/03_shap_families_pt.png)

[English figure](figures/03_shap_families_en.png) · [Descrição / alt text](figures/03_shap_families_alt.md)

## Findings

### 1. Error rises as the held-out unit changes

Across listing, host, neighbourhood and city hold-outs, LightGBM's median absolute percentage error is 23.1% [21.5, 26.5], 24.7% [22.8, 28.2], 27.9% [26.0, 31.1] and 32.8% [29.6, 36.8] in Rio, and 14.3% [13.4, 15.3], 16.7% [15.7, 18.0], 17.0% [15.7, 18.8] and 32.4% [28.9, 36.5] in São Paulo. The median signed error on transfer is −21.9% [−28.9, −4.6] for São Paulo's model on Rio and +24.2% [+17.0, +30.3] for Rio's model on São Paulo. Brackets give 95% crossed-bootstrap intervals. [Validation ladder](results/ladder.csv) · [City transfer](results/transfer.csv)

The São Paulo model tends to price Rio listings too low, while the Rio model tends to price São Paulo listings too high.

### 2. LightGBM leads at the 20% margin within cities

With random listing hold-out, the share of predictions within 20% of the asking price is higher for LightGBM than for ridge by 9.5 percentage points [6.6, 12.5] in Rio and 13.4 points [10.5, 16.3] in São Paulo. On transfer, the differences are −2.5 points [−10.0, 5.0] in Rio and −3.9 points [−7.9, 0.0] in São Paulo. These are 95% simultaneous bands over the assessed margins. [REC differences](results/rec_differences.csv)

LightGBM puts more predictions close to the asking price when it trains and tests in the same city, and loses that advantage on transfer.

### 3. Size and property type matter most to the fitted models

The exponentiated mean absolute SHAP contribution for size and type is ×1.39 [1.36, 1.45] in Rio and ×1.17 [1.15, 1.21] in São Paulo. The corresponding factors for amenities, reviews, nearby listings, calendar and host are ×1.16, ×1.17, ×1.14, ×1.07 and ×1.02 in Rio, and ×1.15, ×1.08, ×1.05, ×1.09 and ×1.02 in São Paulo. Comparing each transferred model with the local model on the same listings, the base gap is −0.376 log points on Rio and +0.376 on São Paulo. The structure contribution partly offsets it, at +0.150 [0.138, 0.159] and −0.152 [−0.155, −0.148] log points, respectively. Brackets give 95% crossed-bootstrap intervals with fitted models held fixed. [Family importance](results/shap_importance.csv) · [Transfer attribution](results/transfer_attribution.csv)

The city models start from different price levels, and the way they use property size and type partly offsets that gap.

## Methods

- [pandas](analysis/summarise.py) and [NumPy](analysis/bootstrap.py) for data and metrics. [scikit-learn `RidgeCV` and LightGBM with the L1 objective](analysis/models.py) on log price, with [`GroupKFold`](analysis/fit.py) for host and neighbourhood hold-outs.
- [Crossed bootstrap](analysis/bootstrap.py) (Owen, 2007), [REC curves](analysis/bootstrap.py) (Bi and Bennett, 2003) and [simultaneous sup-t bands](analysis/bootstrap.py) (Montiel Olea and Plagborg-Møller, 2019).
- [TreeSHAP](analysis/interpret.py) (Lundberg et al., 2020), [accumulated local effects](analysis/interpret.py) (ALE, Apley and Zhu, 2020) and [quantile dotplots](figures.py) (Kay et al., 2016).

## Limitations

- The listings record asking prices. Booked prices are unavailable.
- The data cover one September 2026 snapshot per city.
- The attributions describe fitted predictions. Causal effects are outside the study.
- Transfer is measured between Rio de Janeiro and São Paulo only.

## Data

Inside Airbnb supplied detailed listings and neighbourhood boundaries under CC BY 4.0. The snapshots are from 22 September 2026 for Rio de Janeiro and 14 September 2026 for São Paulo. The build types and filters listings, normalises amenity names and copies the original boundaries. [Inside Airbnb](https://insideairbnb.com/get-the-data/) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [Retrieval record](data/raw/retrieval.json)

The population requires a positive recorded price, coordinates, a neighbourhood and a minimum stay of at most 90 nights, following the threshold for *locação para temporada*. The filter treats a missing price as inactive. If the listing's minimum stay is missing, the build uses `minimum_nights_avg_ntm`, the average calendar minimum stay over the next 365 days. Prices are recorded in Brazilian reais (BRL). The dollar sign is an export artefact. [Lei 8.245/1991, art. 48](https://www.planalto.gov.br/ccivil_03/leis/l8245.htm#art48) · [Inside Airbnb data dictionary][dictionary]

[dictionary]: https://docs.google.com/spreadsheets/d/1iWCNJcSutYqpULSQHlNyGInUvHg2BoUGoNRIGa6Szc4/edit?usp=sharing

## Reproduce locally

Run from this directory. The figures and notebook use the committed tables. To rebuild from raw data, use the snapshots recorded in `data/raw/retrieval.json` and run `build.py`, then `analyse.py` with `fit`, `summarise`, `sensitivity` and `interpret`. The collector discovers the latest available snapshots.

```sh
uv sync --locked --group analysis --group notebook
uv run --locked python figures.py
```

[Notebook](dataverso_004.ipynb)
