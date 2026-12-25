# Predicting Reversal in U.S. Equity Sector Dislocations

Abraham Adegoke · Master in Finance, HEC Lausanne, University of Lausanne  
Advanced Data Analytics · Fall 2026

When a sector moves unusually far from its historical relationship with the S&P 500, can we predict whether it will reverse over the next 20 trading days?

I study nine U.S. sectors using daily data from September 1989 to October 2026. The analysis identifies 1,501 dislocations. After excluding events whose outcomes are unavailable or cross sample boundaries, 970 events remain for training, 217 for validation and 299 for testing.

**Main finding.** The random forest selected on validation achieved a test AUC of 0.528 (95% quarterly block-bootstrap interval 0.456–0.594). I found no reliable evidence that the models could predict reversals out of sample. Both the unfiltered and model-filtered strategies lost money before transaction costs.

## Explore the results

[Interactive dashboard](https://sector-dislocations.streamlit.app) · [Model performance](results/test_metrics.csv) · [Backtest](results/backtest_results.csv) · [Robustness checks](results/robustness_variants.csv)

<!-- Before submission, add the final paper link and the accessible recording URL here. -->

The dashboard reads saved results. To regenerate the paper's tables and figures from the saved CSV files and charts, run [notebook 10](code/10_paper_tables.ipynb) after setup. To rebuild the intermediate data and refit the models, run all 11 notebooks in the order below.

## Setup

Use Python 3.12. In a terminal at the repository root, install the project dependencies in the same Python environment as the notebook kernel.

```bash
python -m pip install -r requirements.txt
python -m pip install jinja2 ipython
```

Use the Jupyter environment provided by Nuvolos. For a local setup without Jupyter, install it with `python -m pip install jupyterlab` and start it with `python -m jupyter lab`.

**Estimated runtime.** Allow roughly 10–20 minutes for the full notebook sequence on a multicore CPU, excluding installation and automated tests. This is a planning estimate based on local timings of representative bootstrap and model-fitting operations. Actual runtime on Nuvolos may vary. No GPU or external computing service is required.

## Data and access

The current repository contains all three input files in `data/raw/`. No additional download is needed for the supplied sample.

| File | Source | Contents |
|---|---|---|
| `ada_data.xlsx` | Refinitiv Datastream, University of Lausanne institutional licence | S&P 500 and nine sector total-return indices, VIX and effective federal funds rate |
| `fred_rates.csv` | Federal Reserve Bank of St. Louis, FRED | Two- and ten-year Treasury yields (DGS2 and DGS10) |
| `etf_prices.csv` | Yahoo Finance via yfinance | Adjusted SPY and sector ETF prices for robustness check R4 |

The data providers retain their rights. The university licence governs the Datastream export. This repository grants no additional redistribution rights. ETF download details are recorded in [the download log](data/raw/etf_prices_download.txt).

### Recreating the Datastream input

With authorised Datastream access, export daily observations from the earliest available date through 5 October 2026. Save the workbook as `data/raw/ada_data.xlsx`. Use the following series labels.

- `S&P 500 COMPOSITE - TOT RETURN IND`
- `S&P500 ES <SECTOR> - TOT RETURN IND` for INFO TECHNOLOGY, ENERGY, CONSUMER STAPLES, MATERIALS, FINANCIALS, HEALTH CARE, CONSUMER DISCRETIONARY, INDUSTRIALS and UTILITIES
- `CBOE SPX VOLATILITY VIX (NEW) - PRICE INDEX`
- `US FED FUNDS EFF RATE (D) - MIDDLE RATE`

On the first worksheet, each side-by-side block begins with a date column. Row 2 contains `Name` in that column and the series labels to its right. Notebook 01 aligns the series, filters NYSE trading sessions and carries forward Treasury yields on bond-market holidays. It downloads FRED yields only if the local rates file is missing.

## Reproduce the analysis

Open each notebook in `code/`, restart its kernel and run all cells before moving to the next one. Notebook 01 creates `data/processed/` automatically. Git ignores this directory. Later notebooks read the intermediate files saved by earlier stages. A full run writes new outputs to the working copy.

| Notebook | Purpose | Main outputs |
|---|---|---|
| [01 · Get data](code/01_get_data.ipynb) | Clean and align the input series | `data/processed/indices.csv` |
| [02 · Dislocations](code/02_dislocation.ipynb) | Estimate rolling market models and detect threshold crossings | Abnormal returns, Z-scores and event counts |
| [03 · Event study](code/03_events_study.ipynb) | Compare five horizons on training events | `results/event_study_by_horizon.csv` |
| [04 · Dataset](code/04_dataset.ipynb) | Build features and labels, remove boundary overlaps and check for look-ahead bias | `data/processed/dataset.csv` |
| [05 · Models](code/05_models.ipynb) | Select models on validation and evaluate on the held-out test period | `results/test_metrics.csv` |
| [06 · Backtest](code/06_backtest.ipynb) | Compare trading rules, hedge ratios and transaction costs | `results/backtest_results.csv` |
| [07 · Robustness](code/07_robustness.ipynb) | Vary the threshold, returns, target and traded instruments | `results/robustness_*.csv` |
| [08 · Learning dynamics](code/08_learning_dynamics.ipynb) | Examine statistical power, retraining and learning curves | `results/learning_*.csv` |
| [09 · Market regimes](code/09_market_regimes.ipynb) | Fit PCA and k-means on training days and compare regimes | `results/regimes_*.csv` |
| [09b · Economic diagnostics](code/09b_economic_diagnostics.ipynb) | Examine reversal sizes and forecast volatility | `results/diagnostics_*.csv` |
| [10 · Paper outputs](code/10_paper_tables.ipynb) | Generate LaTeX tables, figures and a source manifest | `paper/tables/`, `paper/figures/`, `paper/publication_manifest.csv` |

**Reproduction checks.** The cleaned sample should contain 9,335 NYSE sessions. Compare [event counts](results/event_counts.csv) with the 1,501 events detected at the 1.5 threshold and [sample sizes](results/dataset_split.csv) with the 1,486 retained events. The test period starts in 2020. Notebooks 08, 09 and 09b revisit this period for exploratory analysis.

## Tests and local dashboard

From the repository root, run the bootstrap and inference tests with

```bash
python -m pytest -q code/
```

Launch the dashboard locally with

```bash
python -m streamlit run app/Home.py
```

[Configuration](code/config.py) contains the main study parameters. [Shared functions](code/helpers.py) implement data transformations, model evaluation, resampling and portfolio accounting.

## Use of AI tools

Claude and ChatGPT assisted with code, writing and review. Appendix D of the paper describes their respective roles. Notebook headers provide additional attribution.
