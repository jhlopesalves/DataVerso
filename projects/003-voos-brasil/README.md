# The chance of a delay rises through the day

[Notebook](dataverso_003.ipynb) · [DataVerso](../../README.md)

Does a domestic flight's scheduled departure hour go with its chance of leaving more than 15 minutes late? Using ANAC's *Voo Regular Ativo* (VRA) records for 2025 (769,823 regular domestic passenger departures across 365 days), this project examines departure delays across the 24-hour clock in Brasília time. It pairs pandas and NumPy tabulations with a whole-day bootstrap for uncertainty, a day-clustered logistic regression in statsmodels to adjust for airport, airline, month and weekday, a DuckDB duplicate check, and a radial figure in Matplotlib.

## The post

![Um relógio de 24 horas mostra 769.823 voos domésticos regulares realizados em 2025, com a hora prevista de partida (horário de Brasília) no ângulo e o atraso na partida na distância ao centro, em escala não linear que comprime atrasos longos. Os pontos têm quatro cores por faixa de atraso: verde-petróleo escuro para voos adiantados ou no horário, verde-petróleo para atrasos de até 15 minutos, laranja escuro de 15 a 60 minutos e laranja claro acima de 60 minutos. Um anel sólido marca partidas no horário (0 minuto), e uma linha preta mostra o percentil 90 do atraso a cada 20 minutos (de 2 a 35 minutos), com faixa de confiança de 95% por bootstrap de dias. No contorno externo, barras empilhadas pelas mesmas quatro faixas mostram o volume de voos por hora prevista, de 3.001 entre 0h e 1h a 53.915 entre 8h e 9h, destacando os extremos de atraso acima de 15 minutos: 4,5% entre 5h e 6h e 22,8% entre 22h e 23h. No painel inferior, a curva observada (com intervalo de 95% por bootstrap de dias) e a curva tracejada ajustada por aeroporto de origem, companhia aérea, mês e dia da semana (com intervalo de 95% simulado da covariância agrupada por dia) sobem juntas ao longo do dia: a ajustada vai de 5,0% entre 5h e 6h ao pico de 20,5% entre 19h e 20h, ficando em 20,1% entre 22h e 23h.](figures/01_delay_clock_pt.png)

> Em 2025, a chance de um voo doméstico sair com mais de 15 minutos de atraso variou com a hora prevista de partida: de 4,5%, entre os voos previstos das 5h às 6h, a 22,8%, entre os previstos das 22h às 23h.
>
> Os dados são os registros públicos da ANAC, com os 769.823 voos domésticos regulares realizados no ano. Na figura, cada ponto é um voo, disposto como num relógio de 24 horas: o ângulo marca a hora prevista, e a distância ao centro, o atraso.
>
> O que mais me chamou a atenção:
>
> 1. O padrão se repete em todos os meses: as primeiras horas da manhã são sempre as mais pontuais, e o pico cai às 22h em dez dos doze. Dezembro destoa pela intensidade: 44% de atrasos às 22h.
>
> 2. A piora ao longo do dia persiste depois de um ajuste por regressão logística que considera aeroporto de origem, companhia aérea, mês e dia da semana. Já o pico das 22h diminui com o ajuste e se aproxima do patamar das 18h às 20h.
>
> A análise descreve quando os atrasos ocorrem, sem investigar suas causas. Para a piora ao longo do dia, alguns fatores são plausíveis: a propagação de atrasos entre voos da mesma aeronave, o congestionamento acumulado em aeroportos e no espaço aéreo e, talvez, as tempestades de fim de tarde.
>
> Eu esperava apenas calcular a diferença entre a partida prevista e a real e escolher um bom gráfico. Não contava com três problemas: datas deslocadas em dias inteiros, voos que não são independentes entre si e um fuso horário que precisou ser confirmado nos próprios dados.
>
> - 388 registros têm a data real deslocada em dias inteiros, quase todos em quatro serviços noturnos, noite após noite. Seriam centenas de voos antecipados ou adiados em um dia, para quase o mesmo horário? Pouco provável: descontado o dia, o atraso que sobra é comum, o que aponta para erro de data nos registros da ANAC. Esses casos foram corrigidos, sem descartar nenhum voo.
> - Faz sentido tratar 769 mil voos como 769 mil observações independentes? Não muito: voos do mesmo dia compartilham clima, tráfego e imprevistos. A precisão de cada percentual é estimada, então, por um bootstrap que reamostra dias inteiros. Com isso, os intervalos de confiança de 95% chegam a ser 3,3 vezes mais largos que os de Wilson, método usual para proporções, que pressupõe voos independentes.
> - Quanto ao fuso: as durações de ida e volta entre cidades de fusos diferentes coincidem, o que descarta horários locais, e Congonhas só tem partidas programadas entre 6h e 22h, o que descarta o UTC. Sobra o horário de Brasília: a ANAC registra todos os voos nesse fuso, inclusive nos aeroportos de outros fusos.
>
> Depois de dois carrosséis, esta é a primeira imagem única da série, na aposta de que fique mais visível no feed. Reunir nela os dados, a incerteza e uma leitura rápida foi difícil; se deu certo, ainda não sei.
>
> Este é o terceiro #SextaDeDados, série semanal de análises em dados, estatística e visualização. Código, notebook e metodologia: https://lnkd.in/dMSpNNTw
>
> #CiênciaDeDados #Estatística #Python

## Findings

### Late departures climb from 4.5% at 05:00 to 22.8% at 22:00

The clock places all 769,823 departures on `radius = r0 + asinh(delay / 12)` in four delay bands (63.0% early or on time, 22.2% up to 15 minutes late, 12.0% from 15 to 60 minutes, and 2.9% over 60 minutes), ringed by stacked bars of hourly volume from 3,001 flights at 00:00–01:00 to 53,915 at 08:00–09:00. With 95% intervals from a whole-day bootstrap, the share departing more than 15 minutes late rises from 4.5% at 05:00–06:00 (95% CI 4.1%–4.8%) to 20.0% at 17:00–18:00 and 22.8% at 22:00–23:00 (95% CI 21.6%–24.1%). The 90th percentile of delay per 20-minute slot follows the same climb, from 2 minutes in the early morning to 35 minutes at 22:40–23:00.

![A 24-hour clock plots 769,823 domestic scheduled flights that departed in 2025, with scheduled departure time (Brasília time) as the angle and departure delay as distance from the centre on a nonlinear scale that compresses long delays. Dots are coloured in four delay bands: dark teal for early or on-time departures, teal for delays up to 15 minutes, dark orange for 15 to 60 minutes, and light orange for over 60 minutes. A solid ring marks on-time departures (0 minutes), and a black line traces the 90th percentile of delay per 20-minute bin (from 2 to 35 minutes) with a 95% day-bootstrap band. Around the rim, stacked bars in the same four bands show flights per scheduled hour, from 3,001 at 00:00–01:00 to 53,915 at 08:00–09:00, with labels at the lowest and highest shares over 15 minutes late: 4.5% (05:00–06:00) and 22.8% (22:00–23:00). Below, a line chart compares the observed late share (with a 95% day-bootstrap band) and the dashed share adjusted for origin airport, airline, month and weekday (with a 95% band simulated from the day-clustered covariance): the adjusted series rises from 5.0% (05:00–06:00) to a peak of 20.5% (19:00–20:00), and stands at 20.1% in the 22:00–23:00 observed peak hour.](figures/01_delay_clock_en.png)

### Every month repeats the morning low and evening peak, with December worst

In every month of 2025 the lowest late share falls between 04:00 and 07:00 (the 04:00, 05:00 or 06:00 scheduled hours), and in ten of the twelve months the highest share falls at 22:00–23:00. December stands out in intensity, with 44% of departures scheduled at 22:00–23:00 leaving more than 15 minutes late. Excluding December, the remaining eleven months still rise from 4.3% at 05:00–06:00 to 20.9% at 22:00–23:00.

### Adjusting for schedule mix keeps the daytime rise and softens the 22:00 peak

Morning and late-evening schedules serve different airports and airlines. Standardised over all 2025 departures with a logistic regression (`statsmodels` binomial GLM on hour, origin airport, airline, month and weekday, with 95% intervals simulated from the day-clustered covariance), the late share still climbs from 5.0% at 05:00–06:00 to 19.3% at 17:00–18:00 and peaks at 20.5% at 19:00–20:00. At 22:00–23:00, the adjusted share drops from the observed 22.8% to 20.1%, level with 18:00–20:00, indicating that schedule mix accounts for part of that late-evening spike.

## Methods

- **Stack:** Python 3.14 managed with `uv`, checked with `ruff`, `mypy` and `pytest`, importing `pandas`, `numpy`, `scipy`, `statsmodels`, `duckdb`, `airportsdata`, `requests`, `beautifulsoup4`, `matplotlib` and `seaborn`.
- **Population and date-error correction:** [`pipeline/departures.py`](pipeline/departures.py) (`select_population`, `correct_date_errors` in `pandas`) selects regular domestic realised 2025 departures and shifts whole-day timestamp slips whose residual delay lies within the 99th percentile of unflagged delays.
- **Duplicate audit:** [`audits/duplicates.py`](audits/duplicates.py) (`audit_population`, executing [`audits/duplicates.sql`](audits/duplicates.sql) in `duckdb`) checks source rows and selected departures for exact duplicates and repeated flight keys.
- **Day bootstrap and quantiles:** [`analysis/hour_effect.py`](analysis/hour_effect.py) (`day_bootstrap_weights`, `share_late_by_hour`, `delay_quantiles_by_bin`) draws whole-day multiplicities from a uniform multinomial distribution (`numpy.random.Generator.multinomial`), multiplies them against daily flight counts for hourly intervals (alongside `statsmodels` `proportion_confint` Wilson intervals), and passes them as weights to `numpy.quantile(..., method="inverted_cdf")`.
- **Schedule-mix adjustment:** [`analysis/adjustment.py`](analysis/adjustment.py) (`fit_adjusted_shares`) fits a grouped binomial GLM in `statsmodels` (`GLM(..., family=Binomial()).fit(method="newton", cov_type="cluster")`) clustered by calendar day, standardises predictions over all 2025 departures with `scipy.special.expit`, and simulates intervals with `numpy.random.Generator.multivariate_normal` from the clustered covariance.
- **Radial figure:** [`figures.py`](figures.py) (`_delay_radius`, `main`) and [`house_style.py`](house_style.py) draw the polar clock (`radius = r0 + asinh(delay / 12)`), stacked hourly volume ring and lower comparison chart in `matplotlib`.

## Limitations

- The data say when departures leave late, not why: ANAC's justification code is `N/A` in every 2025 row.
- Only one year (2025) is analysed, so the confidence intervals describe precision across 2025's operating days rather than year-to-year variation.
- Overnight, the adjusted shares extrapolate to airports that have no scheduled departures at those hours.

## Data

- Source: ANAC, [*Voo Regular Ativo (VRA)*, 2025](https://sistemas.anac.gov.br/dadosabertos/Voos%20e%20opera%C3%A7%C3%B5es%20a%C3%A9reas/Voo%20Regular%20Ativo%20%28VRA%29/2025/) (file URLs, headers and SHA-256 digests in [`data/processed/manifest.json`](data/processed/manifest.json)).
- Retrieved: 1 December 2026 (files generated by ANAC on 28 November 2026).
- Credit: Agência Nacional de Aviação Civil (ANAC), Brazilian federal open data.

## Files

- [`dataverso_003.ipynb`](dataverso_003.ipynb) — narrative walkthrough of population selection, clock checks, date errors, bootstrap intervals, adjustment and sensitivity variants.
- [`collect.py`](collect.py), [`build.py`](build.py), [`analyse.py`](analyse.py) and [`figures.py`](figures.py) (with [`pipeline/`](pipeline/), [`analysis/`](analysis/) and [`house_style.py`](house_style.py)) — download, data build, statistical models and figure rendering.
- [`data/processed/`](data/processed/) and [`results/`](results/) — committed departures table, provenance manifest and hourly, quantile, adjusted, robustness and monthly tables.
- [`figures/`](figures/) — rendered Delay Clock PNGs in Portuguese and English and [`01_delay_clock_alt.md`](figures/01_delay_clock_alt.md).
- [`audits/`](audits/) and [`tests/`](tests/) — DuckDB duplicate audit and `pytest` suite.

## Run it

```sh
uv sync
uv run python figures.py
```
