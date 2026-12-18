# DataVerso

**Explorations in data, statistics and visualisation.**

DataVerso is where I collect short, independent analytical projects, published as a weekly series on LinkedIn. Each exploration starts with a question and develops it through data, code and statistical reasoning, with particular attention to how the results are communicated visually.

The subjects vary, from language and the humanities to urban and social data. Each project has its own methods, data sources and limitations.

## Explorations

| Project | What it explores | Materials |
| --- | --- | --- |
| **001 Belo Horizonte property transactions** | Declared property values, spatial variation, quality-adjusted trends and clustering around round numbers in municipal ITBI records. | [Project notes](projects/001-bh-itbi/README.md) - [Notebook](projects/001-bh-itbi/dataverso_001.ipynb) |
| **002 Brazilian first names in Censo 2022** | Concentration, the names that mark each birth decade, life cycles and spelling fashions in first names by birth decade, from Censo 2022 data collected through IBGE's API. | [Project notes](projects/002-nomes-brasil/README.md) - [Notebook](projects/002-nomes-brasil/dataverso_002.ipynb) |
| **003 When Brazilian flights leave late** | Departure delays across a 24-hour clock in four delay bands, flights per scheduled hour, and observed and schedule-adjusted shares over 15 minutes late, from ANAC's 2025 flight records. | [Project notes](projects/003-voos-brasil/README.md) - [Notebook](projects/003-voos-brasil/dataverso_003.ipynb) |
| **004 Airbnb nightly prices in Rio de Janeiro and São Paulo** | LightGBM against ridge regression for nightly asking prices, under validation by listing, host and neighbourhood and transfer between cities, with SHAP attributions, from Inside Airbnb data. | [Project notes](projects/004-airbnb-rio-sp/README.md) - [Notebook](projects/004-airbnb-rio-sp/dataverso_004.ipynb) |

## Exploring the work

Each project lives in its own folder under [`projects/`](projects/) with a `uv` environment and a README containing the published post, the English figures, the findings, the methods and limitations, and links to the data and code. Open the notebook and scripts linked there for the step-by-step analysis and the command that rebuilds the figures.

[`catalogue.json`](catalogue.json) lists the editions with a `web/` folder, which jhlopesalves.github.io reads for its DataVerso gallery; `uvx --with pillow pytest tests` checks those folders.

## Licence

- Code: MIT, in [`LICENSE`](LICENSE).
- Text and figures: CC BY 4.0, in [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt).
- IBM Plex fonts: SIL Open Font License 1.1, in [`fonts/OFL.txt`](fonts/OFL.txt).
- Data and third-party material inside figures, such as base-map imagery, remain under their own terms, listed in each project's README.
