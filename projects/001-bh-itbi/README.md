# Belo Horizonte's housing market in ITBI records

[Notebook](dataverso_001.ipynb) · [DataVerso](../../README.md)

Where is housing most expensive in Belo Horizonte, how have recorded property values moved in real terms, and how strongly do declarations cluster at round numbers? Using municipal property-transfer tax (ITBI) records from `pracadata/brazil-itbi` (205,436 house and apartment sales from 2016 to 2025, filtered from 516,725 records spanning January 2008 to September 2026), this project maps street-face prices and compares declared values with tax bases. It uses pandas and NumPy for spatial summaries, statsmodels for a hedonic regression index and a spline-based Poisson bunching model, and Matplotlib with Contextily for the figures and map.

## The post

![Mapa de bolhas dos apartamentos vendidos em Belo Horizonte em 2023 por face de quadra, com tamanho pelo número de vendas e cor pela mediana do valor declarado por metro quadrado.](figures/01_price_map_pt.png)

![Gráfico de linhas da mediana do valor declarado por metro quadrado de apartamentos em Belo Horizonte em três períodos, conforme a distância em linha reta da Praça Sete.](figures/02_distance_gradient_pt.png)

![Gráfico de linhas comparando o índice hedônico ajustado da base de cálculo do ITBI por metro quadrado e a média geométrica bruta de 2016 a 2025, com faixas de decomposição.](figures/03_price_index_pt.png)

![Gráfico em dois painéis mostrando a contagem de vendas por faixa de R$ 10 mil frente a uma curva suave de referência e o excesso percentual nos múltiplos de R$ 50 mil.](figures/04_round_numbers_pt.png)

> Em Belo Horizonte, o metro quadrado mais caro não fica no centro, e o número de imóveis declarados por R$ 1 milhão é o quádruplo do esperado.
>
> Este é o primeiro #SextaDeDados, uma série semanal de análises de dados públicos com estatística, programação e visualização. O código de cada análise está no DataVerso, meu repositório no GitHub. Os dados desta edição são os registros do ITBI, o imposto pago na compra de um imóvel. A Prefeitura de Belo Horizonte publica esses registros como dados abertos; a análise usa mais de 200 mil vendas de casas e apartamentos de 2016 a 2025.
>
> 1. Onde o metro quadrado custa mais. Entre os apartamentos vendidos em 2023, as faces de quadra com mediana do valor declarado a partir de R$ 5 mil por m² ficam sobretudo no Centro-Sul, em bairros como Lourdes, Savassi e Belvedere, e no Buritis.
>
> 2. O metro quadrado mais caro não fica no centro. A mediana do valor por m² é mais alta entre 1 e 2 km da Praça Sete, onde ficam Lourdes, Santo Agostinho e Savassi. Em 2022–2025, foi 40% maior que no primeiro quilômetro, onde metade das vendas é do bairro Centro. O máximo fica na mesma faixa nos três períodos analisados.
>
> 3. A média bruta exagera a queda. Se num ano se vendem mais imóveis antigos, a média cai mesmo que imóveis comparáveis mantenham o valor. Um índice de preços hedônicos corrige isso ao comparar imóveis de mesmo tamanho, idade, tipo e bairro. Medido pela base de cálculo do ITBI (o valor sobre o qual o imposto incide) e corrigido pelo IPCA, o índice caiu para 87 em 2022 e voltou a 98 em 2025 (2016 = 100; IC de 95%: 95,8 a 100,1). A média bruta termina em 94, principalmente porque a parcela de imóveis novos nas vendas caiu de 36% para 20%. Com o valor declarado no lugar da base, o mesmo modelo chega a 115. Nenhum dos dois é o preço de mercado, e a relação entre eles mudou no período.
>
> 4. Declarações se agrupam em números redondos. Entre 2023 e 2025, 22% dos valores declarados entre R$ 55 mil e cerca de R$ 1 milhão são múltiplos exatos de R$ 50 mil. Em relação a uma curva suave ajustada às faixas não redondas, há 73% mais vendas que o previsto em R$ 500 mil e quatro vezes o previsto em R$ 1 milhão. Pope, Pope e Sydnor (2015) encontraram picos nos múltiplos de US$ 50 mil em vendas de imóveis nos Estados Unidos. Na linguística, Krifka (2007) explica por que numerais redondos admitem leituras aproximadas. Essa explicação pode valer também para preços, mas estes dados não permitem testá-la nem separar o preço combinado em número redondo do valor arredondado na declaração.
>
> A análise é exploratória; código, modelos e limitações estão em DataVerso 001: https://lnkd.in/dTzPyrhd
>
> Fonte: Prefeitura de Belo Horizonte, dados abertos (ITBI), via pracadata/brazil-itbi.
>
> #SextaDeDados #VisualizaçãoDeDados #BeloHorizonte #OpenSource #Estatística #CiênciaDeDados #DataScience #Python #Matplotlib #Map #DataVisualization #Plot #RealState #Cluster #Hedonic #MachineLearning

## Findings

### Apartment street faces from R$ 5,000 per m² cluster in Centro-Sul and Buritis

The 13,997 apartment sales of 2023 geocoded to a street-face centroid sit on 4,920 distinct street faces. Classifying street-face medians by transaction quintiles (`numpy.quantile`, with the top quintile starting at R$ 5,000 per m²) places the highest-value faces mainly in Centro-Sul neighbourhoods such as Lourdes, Savassi and Belvedere, alongside a secondary cluster in Buritis.

![A map of Belo Horizonte over a softened topographic base map plots 4,920 street faces as circles sized by 2023 apartment sales (keyed at 1, 10 and 50) and coloured in five quintile bands separated at R$ 2,900, R$ 3,500, R$ 4,100 and R$ 5,000 per square metre. Dark violet circles above R$ 5,000 per square metre concentrate south of Praça Sete around Lourdes, Savassi and Belvedere, and around Buritis.](figures/01_price_map_en.png)

### The priciest square metre is not in the centre

Grouping street-face apartment sales into 1 km haversine distance bands from Praça Sete shows that median IPCA-adjusted declared prices peak between 1 and 2 km in all three periods (2016–2018, 2019–2021 and 2022–2025). In 2022–2025, the 1–2 km band (R$ 5,922 per m², led by Lourdes, Santo Agostinho and Savassi) sits 40% above the 0–1 km band (R$ 4,229 per m², where Centro accounts for half of the 1,716 sales).

![A line chart shows median IPCA-adjusted declared apartment prices per square metre in September 2026 reais across 1 km distance bands from Praça Sete up to 14 km for 2016–2018, 2019–2021 and 2022–2025. All three lines start lower in the 0–1 km band, jump to a sharp peak in the 1–2 km band near R$ 6,000 per square metre, and decline across outer bands.](figures/02_distance_gradient_en.png)

### The raw average overstates the fall

A log-linear hedonic regression (`statsmodels` OLS on 202,204 sales across 192 neighbourhoods, with neighbourhood-clustered standard errors) adjusts real ITBI tax bases per m² for built area, building-age band, property type and neighbourhood. Indexed to 2016 = 100, the adjusted tax-base index fell to 87 in 2022 and recovered to 98 in 2025 (95% CI 95.8–100.1), whereas the unadjusted geometric mean ended at 94 mainly because new builds dropped from 36% of sales in 2016 to 20% in 2025. Fitted to declared values instead of tax bases, the same model reaches 115 in 2025, reflecting a drop in sales declared below the tax base from 69% in 2016 to 24% in 2024 (42% in 2025).

![A line chart indexed to 2016 = 100 compares the adjusted ITBI tax-base index (with 95% confidence lines) against the dashed raw geometric mean from 2016 to 2025, with shaded bands decomposing the gap into building-age band, neighbourhood, and area and type. Both series trough in 2022 and rise to 98 (adjusted) and 94 (raw average) in 2025, with building age accounting for the downward pull.](figures/03_price_index_en.png)

### Declared values cluster at round numbers

Across 58,177 residential sales in 2023–2025 with nominal declared values from R$ 55,000 to under R$ 1,045,000, 22% are exact multiples of R$ 50,000, and R$ 10,000 bins centred on multiples of R$ 50,000 hold 30.5% of sales against 19.8% expected. Compared with a smooth reference fitted to non-round bins by a Poisson regression with a natural cubic spline (`statsmodels` GLM with `cr()`), sales are 73% above expected at R$ 500,000 and 301% above expected (four times the reference) at R$ 1 million.

![Two stacked panels cover nominal declared values from R$ 55,000 to under R$ 1,045,000 in R$ 10,000 bins for 2023–2025. The upper panel shows tall teal bars at multiples of R$ 50,000 rising well above grey non-round bars and a black smooth fitted curve; the lower stem plot shows percentage excess in the round bins, labelled +73% at R$ 500,000 and +301% at R$ 1 million.](figures/04_round_numbers_en.png)

## Methods

- **Stack:** Python 3.14 managed with `uv` and formatted with `ruff`, importing `huggingface_hub` (`hf_hub_download`), `pandas`, `numpy`, `statsmodels.api`, `statsmodels.formula.api`, `contextily` and `matplotlib`.
- **Street-face map and distance gradient:** [`dataverso_001.ipynb`](dataverso_001.ipynb) projects street-face centroids to Web Mercator in `numpy` over `contextily` (`Esri.WorldTopoMap`) tiles, classifies 2023 street-face medians with `numpy.quantile`, and groups 2016–2025 apartment sales into 1 km haversine bands from Praça Sete.
- **Hedonic index and gap decomposition:** [`dataverso_001.ipynb`](dataverso_001.ipynb) fits log-linear models with `statsmodels.formula.api.ols` and neighbourhood-clustered standard errors (`cov_type="cluster"`), then splits the gap between the tax-base index and the raw geometric mean across design-matrix groups in `pandas` and `numpy`.
- **Round-number bunching:** [`dataverso_001.ipynb`](dataverso_001.ipynb) fits a Poisson GLM with a natural cubic spline (`statsmodels.formula.api.glm` with `cr()` and `statsmodels.api.families.Poisson`) to non-round R$ 10,000 bins and rescales predicted counts to the observed total.
- **House style:** [`house_style.py`](house_style.py) (`frame`, `style_axes`, `register_fonts`, `format_brl`) and `add_key` in [`dataverso_001.ipynb`](dataverso_001.ipynb) render the bilingual figures in `matplotlib`.

## Limitations

- Declared values and ITBI tax bases are administrative tax records rather than observed market prices, and the share of sales declared below the tax base fell from 69% in 2016 to 24% in 2024 (42% in 2025), driving the divergence between the two hedonic indices.
- Round-number spikes in declared values cannot separate prices agreed at round figures from values rounded when filing the tax declaration.

## Data

- Source: [Prefeitura de Belo Horizonte ITBI open data](https://ckan.pbh.gov.br/dataset/0e13bf71-5355-47ce-8607-966413b08c0a) via [`pracadata/brazil-itbi`](https://huggingface.co/datasets/pracadata/brazil-itbi/blob/5908d77ed56fc9adb6dbafaf2cb38f34245bcd76/README.md) (`data/belo_horizonte_transactions.parquet`, pinned commit `5908d77ed56fc9adb6dbafaf2cb38f34245bcd76`, fetched on first run; no separate retrieval date is recorded in the repository).
- Credit: "Fonte: Prefeitura de Belo Horizonte, dados abertos" (CC BY 4.0); this is a derived, unofficial work not affiliated with or endorsed by the municipality.
- Base map: Esri World Topo Map (© Esri and contributors; [static-map terms](https://doc.esri.com/en/arcgis-online/latest/reference/static-maps.html)).

## Files

- [`dataverso_001.ipynb`](dataverso_001.ipynb) — data download, filtering, audit tables, spatial analysis, hedonic regressions, bunching model and figure generation.
- [`house_style.py`](house_style.py) — typography, colour palette, framing and number formatters for Matplotlib.
- [`figures/`](figures/) — five rendered PNG compositions (the audit bar chart and four carousel charts) in Portuguese and English.

## Run it

```sh
uv sync
uv run --with jupyterlab jupyter lab dataverso_001.ipynb
```
