# Brazilian first names in Censo 2022

[Notebook](dataverso_002.ipynb) · [DataVerso](../../README.md)

How did Brazilian first names change from one birth decade to the next? Using IBGE's *Nomes no Brasil* rankings and SIDRA age tables from Censo Demográfico 2022 (128,458 first names and the birth decades of 186 million residents, from the 1930s to the 2020s), this project traces name concentration, generational names, popularity trajectories and spelling fashions. It combines concentration indices and Hill numbers in pandas, NumPy and SciPy with Hardie's Log Ratio from corpus linguistics, k-means clustering in scikit-learn and charts in Matplotlib.

## The post

![Dois painéis de barras horizontais empilhadas mostram a parcela dos dez nomes mais comuns por década de nascimento, de 1930 a 2020, para nomes femininos e masculinos.](figures/01_top_names_pt.png)

![Curvas em crista mostram os dez nomes mais característicos de cada década de nascimento, de Therezinha (1930) a Gael (2020), com total de pessoas e percentual nascido no pico.](figures/02_generations_pt.png)

![Cinco painéis pequenos mostram trajetórias que sobem e caem e um painel maior em destaque mostra os 57 nomes que perderam espaço até os anos 1970 e voltaram a crescer.](figures/03_life_cycles_pt.png)

![Cinco faixas espelhadas comparam entre nomes femininos e masculinos a parcela com k w y, th, consoantes dobradas, -son e -ton de 1930 a 2020.](figures/04_spelling_pt.png)

> Entre as pessoas com nomes femininos nascidas nos anos 1950, bastam 25 nomes para reunir metade delas. Nos anos 1980, são necessários 80; nos anos 2010, bastam de novo 37. Os nomes se diversificaram durante décadas e, depois dos anos 1990, voltaram a se concentrar.
>
> Este é o segundo #SextaDeDados, série semanal em que analiso um conjunto de dados público, com o código aberto no DataVerso. Desta vez, coletei diretamente da API do IBGE os primeiros nomes do Censo Demográfico 2022: 16 mil páginas, 128 mil nomes e a década de nascimento de 186 milhões de pessoas.
>
> 1. O peso dos nomes mais comuns. Maria chegou a 31% das pessoas com nomes femininos nascidas nos anos 1950, caiu para 4% nos anos 1990 e voltou a 13% nos anos 2020. José fez o mesmo caminho até 2%, mas não voltou. Entre os nomes femininos e entre os masculinos, os dez mais comuns de cada década reuniam mais de 40% das pessoas nos anos 1940 e 1950, cerca de 20% nos anos 1980 e 1990, e perto de um terço nos anos 2020.
>
> 2. Cada geração tem os seus nomes. Com o Log Ratio, uma medida da linguística de corpus, encontrei o nome mais característico de cada década: Therezinha até os anos 1930, Amarildo nos 1960, Jéssica nos 1990, Gael nos 2020. Há 450 mil Jéssicas no Brasil, e 73% delas nasceram nos anos 1990. É difícil não ver as Copas de 1962 e 1994 em Amarildo e em Romário, outro nome característico dos anos 1990.
>
> 3. Os nomes têm ciclos de vida. Agrupei as trajetórias de 863 nomes com k-médias. Cinco dos seis grupos mostram fases de um mesmo ciclo: subir, atingir um pico e cair. O sexto fez o contrário: 57 nomes que perderam espaço até os anos 1970 e voltaram, como João, Pedro e Miguel, e nomes de avós como Alice, Helena, Cecília, Joaquim e Aurora.
>
> 4. A grafia também tem modas. Nomes com k, w ou y, th, consoante dobrada ou terminação -son e -ton passaram de 4% dos nascidos nos anos 1950 para 20% nos anos 2000. Essas modas têm sexo: -son (Anderson, Edson, Robson) chegou a 9% dos nomes masculinos nos anos 1980 e quase sumiu; as consoantes dobradas (Isabella, Emilly) são sobretudo femininas; o th (Matheus, Arthur, Thiago) segue subindo entre os masculinos. E a moda de k, w e y antecedeu a norma em décadas: o Formulário Ortográfico de 1943 as reservava a casos especiais, e só o Acordo de 1990, em vigor no Brasil desde 2009, as incluiu no alfabeto.
>
> O IBGE conta só a primeira palavra do nome, então Maria Eduarda entra como Maria, o que pode exagerar a concentração recente; nomes com menos de 20 pessoas não são divulgados; e os dados descrevem pessoas vivas em 2022. Um nome é feminino ou masculino quando ao menos 95% das pessoas com ele são do mesmo sexo. Todas as tabelas foram recalculadas, célula por célula, por uma segunda implementação independente.
>
> Código, dados e método: https://lnkd.in/dkvvH8tj
>
> Fonte: IBGE, Censo Demográfico 2022, Nomes no Brasil.
>
> #SextaDeDados #Censo2022 #IBGE #Linguística #LinguísticaDeCorpus #Estatística  #CiênciaDeDados #VisualizaçãoDeDados #AnáliseDeDados #Python  #OpenSource

## Findings

### The ten most common names lost half their weight, then rose again

Within women's names, each decade's ten most common names held 41% of listed people in the 1940 and 1950 labels, fell to 19% in the 1980 and 1990 labels, and rose to 33% in the 2020 label; within men's names, the top-ten share went from 43% and 42% to 20% and back to 30%. Maria went from 31% of women's names in 1950 to 4% in 1990 and 13% in 2020, while José fell from 15% to 2% without rebounding. Half-coverage counts (`n50`) and Hill numbers of order 1 and 2 (`scipy.stats.entropy` and inverse squared shares) follow the same arc: 25 women's names covered half of bearers in 1950, 80 in 1980 and 37 in 2010 (men's: 20, 51 and 27), and concentration still rises after 1990 without each decade's 20 commonest names.

![Two panels of horizontal bars, women's names above and men's below, one bar per birth decade from 1930 to 2020. Each bar is made of the decade's ten most common names as blocks sized by their share. Maria's and José's blocks dominate until the 1960s; the bars shrink to about a fifth of people in the 1980s and 1990s and grow again to about a third, with João back at the top of men's names, followed by Davi and Miguel.](figures/01_top_names_en.png)

### Every generation has its own names

Ranked by Hardie's Log Ratio against the other nine decades pooled (among names reaching at least 1 in 2,000 listed people in a decade and peaking there), the most distinctive names from 1930 to 2020 are Therezinha, Darci, Creusa, Amarildo, Valdirene, Éder, Jéssica, Kailane, Sophia and Gael. Brazil has 450,000 people named Jéssica, 73% of them counted under the 1990 label, and 87% of the 111,000 people named Gael fall under the 2020 label.

![A ridgeline of ten names, one per birth decade from Therezinha (1930) to Gael (2020). Each wave shows the name's share across all decades, scaled to its own peak, and the peaks move diagonally from top left to bottom right. A table on the right gives each name's number of bearers and the share counted under its peak decade.](figures/02_generations_en.png)

### Names have life cycles, and one of them is the comeback

Clustering standardised base-10 log trajectories (`scipy.stats.zscore`) across the ten decades with k-means (`sklearn.cluster.KMeans`, `k = 6`) splits the 863 names reaching 1 in 2,000 people into five rise-peak-fall cohorts and one comeback group of 57 names. That comeback group lost share until the 1970s and grew again, combining perennial men's names such as João, Pedro and Miguel with older names such as Alice, Helena, Cecília, Joaquim and Aurora. Because `silhouette_score` declines smoothly from three to ten clusters, `k = 6` is a choice of resolution, though a comeback group sharing 27 to 56 of those 57 names also forms at five, seven and eight clusters.

![Five small panels show the median trajectory and spread of five groups of names: falling since 1930, peaking in the 1960s, in the 1970s and 1980s, in the 1990s, and rising. A large teal panel shows the sixth group, 57 names that lost ground until the 1970s and then grew again, with João, Pedro and Miguel highlighted.](figures/03_life_cycles_en.png)

### First-name spelling has its fashions too

Regular-expression matching (`pandas.Series.str.contains`) on IBGE's unaccented forms shows that names with `k`, `w` or `y`, `th`, a doubled consonant letter, or `-son` or `-ton` rose from 4% of the 1950 label to 20% of the 2000 label. Several fashions divide by sex class: `-son` reached 9% of men's names in 1980 and fell to 1% in 2020, doubled consonants (mainly `ll` and `nn`) reached 9% of women's names in 2010, and `th` rose to 8% of men's names in 2020. An earlier layer of `th` and doubled letters appears in the 1930 label in names such as Therezinha, Thereza and Anna, predating Brazil's 1943 spelling rules.

![Five mirrored rows, one per spelling feature, labelled with large letters: k w y, th, ll nn, -son and -ton. In each row, the share of women's names with the feature is drawn above a central line and the share of men's names below it, by birth decade from 1930 to 2020, on one scale. k w y grows for both, th mostly for men, doubled letters mostly for women, and -son and -ton appear almost only below the line, peaking around the 1980s.](figures/04_spelling_en.png)

## Methods

- **Stack:** Python 3.14 managed with `uv`, checked with `ruff`, `mypy` and `pytest`, importing `pandas`, `numpy`, `requests`, `scipy.stats` (`entropy`, `zscore`), `scipy.interpolate` (`PchipInterpolator`), `sklearn.cluster` (`KMeans`), `sklearn.metrics` (`silhouette_score`), `threadpoolctl` (`threadpool_limits`) and `matplotlib` (with [`house_style.py`](house_style.py)).
- **Hill numbers:** `concentration` in [`dataverso_002.ipynb`](dataverso_002.ipynb) computes top-ten shares, half-coverage `n50`, order-1 Hill numbers via `np.exp(entropy(counts))` (`numpy`, `scipy.stats.entropy`) and order-2 Hill numbers via inverse squared shares in `pandas`.
- **Hardie's Log Ratio:** [`dataverso_002.ipynb`](dataverso_002.ipynb) ranks generational names with `np.log2` (`numpy`) of each name's decade share divided by its smoothed share across the other nine decades pooled in `pandas`.
- **Life-cycle k-means (`k = 6`):** `fit_life_cycles` in [`dataverso_002.ipynb`](dataverso_002.ipynb) standardises `np.log10` decade trajectories with `scipy.stats.zscore` and clusters them with `sklearn.cluster.KMeans` (under `threadpoolctl.threadpool_limits`), scored across resolutions with `sklearn.metrics.silhouette_score`.
- **Spelling patterns:** [`dataverso_002.ipynb`](dataverso_002.ipynb) matches the five unaccented orthographic features with regular expressions via `pandas.Series.str.contains` within national sex classes.
- **Independent audit:** [`audit/`](audit/) (`recompute_tables.py`, `recompute_class_tables.py`, `recompute_robustness.py`, `recompute_after_notebook.py` and `compare.py`) recomputes every processed and results table from raw API JSON responses without importing project code and fails on any difference.

## Limitations

- IBGE counts only the first word of the name (after stripping short particles such as *de* and *da*), collapsing compound names such as Maria Eduarda onto Maria and inflating post-1990 concentration, whereas unaccented separate spellings such as Sophia and Sofia pull measured concentration down.
- Rankings omit names with fewer than 20 bearers nationally or within a birth decade, removing a larger share of smaller cohorts (1930, 1940 and 2020).
- Decade tables count residents alive on 1 August 2022 rather than births, skewing older decades towards women among survivors, and IBGE leaves its birth-decade boundaries undefined.

## Data

- Source: IBGE, [*Nomes no Brasil* ranking API](https://servicodados.ibge.gov.br/api/v3/nomes/2022/localidade/0/ranking/nome) and [SIDRA table 9514](https://servicodados.ibge.gov.br/api/v3/agregados/9514/metadados) from Censo Demográfico 2022 (endpoints and SHA-256 digests in [`data/processed/manifest.json`](data/processed/manifest.json)).
- Retrieved: 26 November 2026.
- Credit: "IBGE, Censo Demográfico 2022, Nomes no Brasil" and "IBGE, Censo Demográfico 2022, tabela 9514 (SIDRA)".

## Files

- [`dataverso_002.ipynb`](dataverso_002.ipynb) — analysis of coverage, concentration, generational names, life cycles and spelling, plus figure rendering.
- [`collect.py`](collect.py), [`build.py`](build.py), [`check_outputs.py`](check_outputs.py) and [`house_style.py`](house_style.py) — API downloader, validated Parquet builder, output regression checker and Matplotlib house style.
- [`data/processed/`](data/processed/) and [`results/`](results/) — committed Parquet inputs, provenance manifest and CSV result tables.
- [`figures/`](figures/) — four rendered PNG compositions in Portuguese and English.
- [`audit/`](audit/) and [`tests/`](tests/) — independent recomputation from raw API responses and `pytest` build tests.

## Run it

```sh
uv sync
uv run jupyter nbconvert --execute --to notebook --inplace dataverso_002.ipynb
```
