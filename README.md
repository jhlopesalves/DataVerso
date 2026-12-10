# DataVerso

**Explorations in data, statistics and visualisation.**

DataVerso is where I collect short, independent analytical projects published as part of **#SextaDeDados**. Each exploration starts with a question and develops it through data, code and statistical reasoning, with particular attention to how the results are communicated visually.

The subjects vary, from language and the humanities to urban and social data. Each project has its own methods, data sources and limitations.

## Explorations

| Project | What it explores | Materials |
| --- | --- | --- |
| **001 · Belo Horizonte property transactions** | Declared property values, spatial variation, quality-adjusted trends and clustering around round numbers in municipal ITBI records. | [Project notes](projects/001-bh-itbi/README.md) · [Notebook](projects/001-bh-itbi/dataverso_001.ipynb) |
| **002 · Brazilian first names in Censo 2022** | Concentration, the names that mark each birth decade, life cycles and spelling fashions in first names by birth decade, from Censo 2022 data collected through IBGE's API. | [Project notes](projects/002-nomes-brasil/README.md) · [Notebook](projects/002-nomes-brasil/dataverso_002.ipynb) |
| **003 · When Brazilian flights leave late** | The share of domestic departures more than 15 minutes late by scheduled hour, with day-bootstrap uncertainty, a model-based adjustment for airport and airline mix, and robustness checks, from ANAC's 2025 flight records. | [Project notes](projects/003-voos-brasil/README.md) · [Notebook](projects/003-voos-brasil/dataverso_003.ipynb) |
| **004 · Airbnb nightly prices in Rio de Janeiro and São Paulo** | LightGBM against ridge regression for nightly asking prices, under validation by listing, host and neighbourhood and transfer between cities, with SHAP attributions, from Inside Airbnb data. | [Project notes](projects/004-airbnb-rio-sp/README.md) · [Notebook](projects/004-airbnb-rio-sp/dataverso_004.ipynb) |

## Exploring the work

Each project lives in a numbered directory under [`projects/`](projects/). Start with its README for the research question, data provenance, setup in its own uv environment and methodological limitations, then open the notebook to follow the analysis and its figures. Some projects require separately obtained data or map resources.

## Licence

- Code: MIT, in [`LICENSE`](LICENSE).
- Text and figures: CC BY 4.0, in [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt).
- IBM Plex fonts: SIL Open Font License 1.1, in [`fonts/OFL.txt`](fonts/OFL.txt).
- Data and third-party material inside figures, such as base-map imagery, remain under their own terms, listed in each project's README.
