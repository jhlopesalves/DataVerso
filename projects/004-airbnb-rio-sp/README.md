# Airbnb nightly prices in Rio de Janeiro and São Paulo

[Notebook](dataverso_004.ipynb) - [DataVerso](../../README.md)

How accurately can a model predict the nightly asking price of an Airbnb listing it has never seen, and what happens when it has never seen the host, the neighbourhood or the city either? Using Inside Airbnb's September 2026 listings for Rio de Janeiro (44,111) and São Paulo (42,533), this project compares LightGBM with ridge regression under four validation designs: random listings, whole hosts, whole neighbourhoods and the other city. It pairs grouped cross-validation with a crossed bootstrap over hosts and neighbourhoods, REC curves with simultaneous bands, and TreeSHAP attributions.

## The post

![Diferença entre as curvas REC do LightGBM e da regressão ridge, com intervalos simultâneos, para anúncios novos e transferência entre cidades.](figures/01_rec_difference_pt.png)

![Erro percentual mediano e distribuição das razões entre a diária prevista pelo LightGBM e a anunciada, por cidade e desenho de validação.](figures/02_ladder_pt.png)

![Distribuições das contribuições SHAP por família de variáveis, com a contribuição absoluta média em cada cidade.](figures/03_shap_families_pt.png)

> Dentro de cada cidade, o LightGBM prevê a diária de anúncios do Airbnb bem melhor que uma regressão ridge, mas a ridge resiste melhor à troca de cidade. Treinados com os anúncios de São Paulo e testados nos do Rio, os dois não se distinguem (erro percentual mediano de 32,8% no LightGBM e 31,6% na ridge); no sentido inverso, a ridge erra menos (28,4% contra 32,4%).
>
> Os dados são do Inside Airbnb, coletados em setembro de 2026: 44.111 anúncios no Rio e 42.533 em São Paulo, com estadia mínima de até 90 noites. Os dois modelos foram testados de quatro formas: em anúncios separados ao acaso, de anfitriões ausentes do treino, de bairros ausentes do treino e da outra cidade.
>
> O que mais me chamou a atenção:
>
> 1. Na validação aleatória, o LightGBM erra 23,1% no Rio e 14,3% em São Paulo; a ridge, 30,1% e 20,3%. Com anfitriões ou bairros fora do treino, o erro da ridge sobe até 0,9 ponto, e o do LightGBM, até 4,8. Mesmo com bairros fora do treino, o LightGBM erra 3,1 pontos a menos no Rio e 3,7 em São Paulo.
>
> 2. Treinado com os anúncios do Rio, o LightGBM ainda ordena os de São Paulo melhor que a ridge (correlação de Spearman de 0,62 contra 0,58), mas erra o nível das diárias: o modelo de São Paulo subestima a diária típica do Rio em 21,9%, e o do Rio superestima a de São Paulo em 24,2%. Nos mesmos anúncios, a decomposição SHAP atribui a diferença entre os modelos das duas cidades ao valor de base (o do Rio é 46% mais alto), em parte compensada por tamanho e tipo do imóvel.
>
> 3. Tamanho e tipo do imóvel são o grupo de variáveis que mais pesa nas duas cidades, mas no Rio pesam o dobro na escala log: em média, multiplicam ou dividem a diária prevista por 1,39, contra 1,17 em São Paulo.
>
> Pois é, Airbnb é um clichê em ciência de dados. O que me convenceu a usá-lo foi a comparação entre modelos: treinar um modelo com os anúncios de uma cidade e testá-lo nos da outra, com uma regressão simples e um modelo de boosting. E gosto muito de ver um modelo simples e clássico se sair bem diante de um mais moderno e sofisticado.
>
> - Por que não basta separar anúncios ao acaso para o teste? Anúncios do mesmo anfitrião se parecem, e em São Paulo 46% deles são de anfitriões com 10 ou mais.
> - Anúncios se agrupam em anfitriões e em bairros ao mesmo tempo, por isso os intervalos de 95% vêm de um bootstrap cruzado, que reamostra os dois juntos (Owen, 2007).
> - O LightGBM minimiza o erro absoluto no log da diária, o que mira a mediana e limita o peso de diárias extremas.
>
> Interpretar modelos clássicos é uma habilidade que costuma ficar à sombra de LLMs e MLOps, e é um dos temas que mais me interessam. Tornar o SHAP legível, para mim e para quem lê, levou muitas tentativas e ainda é um desafio: criar gráficos e aplicar técnicas voltados à interpretação de modelos clássicos.
>
> Esta é a quarta edição do DataVerso, série semanal de análises de dados. Código e notebook: https://github.com/jhlopesalves/DataVerso/tree/main/projects/004-airbnb-rio-sp
>
> #CiênciaDeDados #Estatística #Python

## Findings

### LightGBM leads within each city, and ridge holds up better across cities

With random listing hold-out, LightGBM's median absolute percentage error (MdAPE) is 23.1% against ridge's 30.1% in Rio, and 14.3% against 20.3% in São Paulo. The paired differences, LightGBM minus ridge, are −6.9 percentage points [−8.9, −5.5] and −6.0 [−7.1, −5.1], and with neighbourhoods held out they are still −3.1 [−5.3, −1.8] and −3.7 [−4.5, −3.0]. From random listings to held-out neighbourhoods, ridge's MdAPE rises by 0.9 points [0.3, 2.1] in Rio and 0.5 [0.2, 1.0] in São Paulo, and LightGBM's by 4.8 [3.2, 6.4] and 2.7 [1.9, 4.0]. On transfer, the difference is +1.2 points [−3.1, 4.0] for the models trained on São Paulo's listings and tested on Rio's, and +4.0 [1.1, 6.7] in the other direction. At a 20% error margin, the REC difference is +9.5 listings per 100 [6.6, 12.5] in Rio and +13.4 [10.5, 16.3] in São Paulo with random hold-out, and −2.5 [−10.0, 5.0] and −3.9 [−7.9, 0.0] on transfer, with 95% simultaneous bands over the assessed margins. On transfer to São Paulo, LightGBM still ranks listings better than ridge (Spearman difference +0.041 [0.009, 0.075]), and the two cannot be distinguished in mean absolute log error (+0.007 [−0.013, 0.025]). Brackets give 95% crossed-bootstrap intervals. [Validation ladder](results/ladder.csv) - [Model differences](results/model_differences.csv) - [Ladder differences](results/ladder_differences.csv) - [REC differences](results/rec_differences.csv)

LightGBM is the better model when it trains and tests in the same city. Trained on one city's listings and tested on the other's, it loses that lead in median percentage error, although it still orders São Paulo's listings better.

### Across cities, the predictions shift in level

Across listing, host, neighbourhood and city hold-outs, LightGBM's MdAPE is 23.1% [21.5, 26.5], 24.7% [22.8, 28.2], 27.9% [26.0, 31.1] and 32.8% [29.6, 36.8] in Rio, and 14.3% [13.4, 15.3], 16.7% [15.7, 18.0], 17.0% [15.7, 18.8] and 32.4% [28.9, 36.5] in São Paulo. Hosts and neighbourhoods are crossed rather than nested, so neither hold-out is harder by construction, and in São Paulo their MdAPEs differ by +0.3 points [−0.3, 1.1]. Compared with the neighbourhood hold-out, transfer raises MdAPE by 15.4 points [11.4, 19.4] in São Paulo; in Rio the difference, +4.9 [−0.4, 8.2], cannot be distinguished from zero. The median signed error on transfer is −21.9% [−28.9, −4.6] for the model trained on São Paulo's listings and tested on Rio's, and +24.2% [+17.0, +30.3] in the other direction. With that median shift removed, the MdAPE on transfer is 31.5% [27.3, 37.0] in Rio and 24.5% [23.1, 26.0] in São Paulo, above each city's neighbourhood hold-out by 3.6 points [0.3, 7.3] and 7.5 [6.2, 8.4]. [Validation ladder](results/ladder.csv) - [Ladder differences](results/ladder_differences.csv) - [City transfer](results/transfer.csv)

The São Paulo model tends to price Rio listings too low, while the Rio model tends to price São Paulo listings too high. Correcting the price level removes part of the extra error, not all of it.

### Size and property type weigh most in both cities, about twice as much in Rio

The exponentiated mean absolute SHAP contribution for size and type is ×1.39 [1.36, 1.45] in Rio and ×1.17 [1.15, 1.21] in São Paulo; on the log scale, Rio's is 2.06 times São Paulo's. The corresponding factors for amenities, reviews, nearby listings, calendar and host are ×1.16, ×1.17, ×1.14, ×1.07 and ×1.02 in Rio, and ×1.15, ×1.08, ×1.05, ×1.09 and ×1.02 in São Paulo. Comparing each transferred model with the local model on the same listings, the base gap is −0.376 log points on Rio and +0.376 on São Paulo. The structure contribution partly offsets it, at +0.150 [0.138, 0.159] and −0.152 [−0.155, −0.148] log points, respectively. This splits the disagreement between the two cities' models, not the transferred model's error against the asking price. Brackets give 95% crossed-bootstrap intervals with fitted models held fixed. [Family importance](results/shap_importance.csv) - [Transfer attribution](results/transfer_attribution.csv)

The city models start from different price levels, and the way they use property size and type partly offsets that gap.

## Methods

- **Stack:** Python 3.14 managed with `uv`, checked with `ruff`, `mypy` and `pytest`, importing `pandas`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `pyarrow`, `duckdb`, `requests`, `beautifulsoup4` and `matplotlib`.
- **Population:** typed and filtered listings, normalised amenity names and the original neighbourhood boundaries, built in pandas ([`pipeline/`](pipeline/)), with a DuckDB audit that recomputes every population step from the raw files ([`audits/population.sql`](audits/population.sql)).
- **Models:** scikit-learn `RidgeCV` and LightGBM with the L1 objective, both on log price, LightGBM averaged over three seeds ([`analysis/models.py`](analysis/models.py)).
- **Validation:** random five-fold splits, `GroupKFold` by host and by neighbourhood, and transfer between the two cities ([`analysis/fit.py`](analysis/fit.py)).
- **Uncertainty:** a crossed (pigeonhole) bootstrap over hosts and neighbourhoods with the predictions held fixed (Owen, 2007), and REC curves (Bi and Bennett, 2003) with simultaneous sup-t bands (Montiel Olea and Plagborg-Møller, 2019) ([`analysis/bootstrap.py`](analysis/bootstrap.py), [`analysis/summarise.py`](analysis/summarise.py)).
- **Sensitivity:** price-tail trimming, the nearby-listings radius and the number of folds ([`analysis/sensitivity.py`](analysis/sensitivity.py)).
- **Interpretation:** TreeSHAP (Lundberg et al., 2020) by feature family, the attribution of the two city models' disagreement, grouped permutation importance and accumulated local effects (Apley and Zhu, 2020) ([`analysis/interpret.py`](analysis/interpret.py)).
- **Figures:** the REC difference with simultaneous bands, quantile dotplots (Kay et al., 2016) with Gaussian kernel density outlines, and SHAP beeswarms by family, in Matplotlib ([`figures.py`](figures.py), [`house_style.py`](house_style.py)).

## Limitations

- The listings record asking prices. Booked prices are unavailable.
- The data cover one September 2026 snapshot per city.
- The attributions describe fitted predictions. Causal effects are outside the study.
- Transfer is measured between Rio de Janeiro and São Paulo only.

## Data

- Source: Inside Airbnb, [detailed listings and neighbourhood boundaries](https://insideairbnb.com/get-the-data/) for Rio de Janeiro (snapshot of 22 September 2026) and São Paulo (14 September 2026) (URLs, dates and hashes in [`data/raw/retrieval.json`](data/raw/retrieval.json), population steps in [`data/processed/manifest.json`](data/processed/manifest.json)).
- Population: a positive recorded price, coordinates, a neighbourhood and a minimum stay of at most 90 nights. Brazilian law caps a seasonal rental (*locação para temporada*) at 90 days ([Lei 8.245/1991, art. 48](https://www.planalto.gov.br/ccivil_03/leis/l8245.htm#art48)), and the filter applies that cap to the listing's minimum stay. A missing price marks an inactive listing; a missing minimum stay falls back to `minimum_nights_avg_ntm`, the average calendar minimum over the next 365 days.
- Currency: prices are in Brazilian reais (BRL); the dollar sign is an export artefact ([Inside Airbnb data dictionary](https://docs.google.com/spreadsheets/d/1iWCNJcSutYqpULSQHlNyGInUvHg2BoUGoNRIGa6Szc4/edit?usp=sharing)).
- Credit: Inside Airbnb, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Files

- [`dataverso_004.ipynb`](dataverso_004.ipynb) — walkthrough of the population, hosts and neighbourhoods, features, the validation ladder, transfer, sensitivity and interpretability.
- [`collect.py`](collect.py), [`build.py`](build.py), [`analyse.py`](analyse.py) and [`figures.py`](figures.py) (with [`pipeline/`](pipeline/), [`analysis/`](analysis/) and [`house_style.py`](house_style.py)) — download, data build, models and intervals, and figure rendering.
- [`data/processed/`](data/processed/) and [`results/`](results/) — committed listings, amenities, boundaries and provenance manifest, and the ladder, model-difference, REC, transfer, sensitivity and SHAP tables.
- [`figures/`](figures/) — the three figures in Portuguese and English, with alt text in [`01_rec_difference_alt.md`](figures/01_rec_difference_alt.md), [`02_ladder_alt.md`](figures/02_ladder_alt.md) and [`03_shap_families_alt.md`](figures/03_shap_families_alt.md).
- [`web/`](web/) — the figures as shown on jhlopesalves.github.io: plot-only SVGs, their captions and alt text in `figures.json` (generated), and the finding, limitation and tab labels in `edition.json` (written by hand).
- [`audits/`](audits/) and [`tests/`](tests/) — DuckDB population audit and `pytest` suite.

## Run it

```sh
uv sync --locked --group analysis --group notebook
uv run --locked python figures.py
uv run --locked python figures.py --web
```
