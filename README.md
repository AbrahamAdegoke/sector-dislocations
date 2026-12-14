# Predicting Reversal in U.S. Equity Sector Dislocations

Semester project, Advanced Data Analytics, HEC Lausanne, Fall 2026. Author: Abraham Adegoke.

Sectors sometimes move far away from their usual behaviour relative to the market. This project detects these
dislocations in nine S&P 500 sectors (1989–2026) and tests whether they reverse or persist, whether this can be
predicted with logistic regressions and a random forest, whether the prediction has economic value, and what
dislocations tell us about future risk.

- Paper: `paper.pdf`
- Recording (about 15 minutes): LINK TO ADD
- Interactive results: https://sector-dislocations.streamlit.app

## 1. Install

Python 3.12 (the version used for the results).

```
pip install -r requirements.txt
```

## 2. Get the data

| Data | Source | In the repository? |
|---|---|---|
| S&P 500 and nine sector total-return indices, VIX, Fed Funds rate | Refinitiv Datastream | **No** (licensed) |
| 2-year and 10-year Treasury yields (DGS2, DGS10) | FRED | Yes, `data/raw/fred_rates.csv` |
| SPY and SPDR sector ETF prices (check R4 only) | Yahoo Finance, via yfinance | Yes, `data/raw/etf_prices.csv` |

**Datastream is licensed** (accessed through the University of Lausanne). Its licence does not allow the data to be
shared, so the file is not in the repository. To run the code, a user with Datastream access must export the
following daily series, from the earliest date available to 5 October 2026, into one Excel file saved as `data/raw/ada_data.xlsx`:

- `S&P 500 COMPOSITE - TOT RETURN IND`
- `S&P500 ES <SECTOR> - TOT RETURN IND` for the nine sectors: Info Technology, Energy, Consumer Staples, Materials,
  Financials, Health Care, Consumer Discretionary, Industrials, Utilities
- `CBOE SPX VOLATILITY VIX (NEW) - PRICE INDEX`
- `US FED FUNDS EFF RATE (D) - MIDDLE RATE`

The Excel export may contain several side-by-side blocks. Each block starts with a date column, and its second row
holds the series names, with `Name` in the date column. Notebook 01 reads this layout and checks the result.

The FRED and Yahoo files are committed, so no download is needed. Notebook 01 downloads FRED again only if
`fred_rates.csv` is missing. `data/raw/etf_prices_download.txt` records when and how the ETF prices were downloaded.

## 3. Run

Run the notebooks in `code/` in this order. Each one runs from top to bottom in a fresh kernel, reads the output of
the previous ones and saves its own.

| Notebook | What it does | Main output |
|---|---|---|
| `01_get_data` | Merge and clean the data (NYSE trading days only) | `data/processed/` |
| `02_dislocation` | Market model, abnormal returns, Z-scores, events | `data/processed/`, `results/event_counts.csv` |
| `03_events_study` | Event study and choice of horizon (training period) | `results/event_study_*`, `figures/` |
| `04_dataset` | Features, target, split, look-ahead check | `data/processed/dataset.csv` |
| `05_models` | Model selection on validation, single test evaluation | `results/test_metrics.csv` |
| `06_backtest` | Trading strategy with costs | `results/backtest_*` |
| `07_robustness` | Variants R1–R4 | `results/robustness_*` |
| `08_learning_dynamics` | Exploratory: power, retraining, learning curves | `results/learning_*` |
| `09_market_regimes` | Exploratory: PCA and k-means regimes | `results/regimes_*` |
| `09b_economic_diagnostics` | Exploratory: reversal size and volatility models | `results/diagnostics_*` |
| `10_paper_tables` | Tables and figures of the paper | `paper/tables/`, `paper/figures/` |

All parameters are in `code/config.py` and shared functions in `code/helpers.py`. The automated tests run with:

```
pytest code/
```

The Streamlit app reads the saved results and runs locally with `streamlit run app/Home.py`.

**Running time.** About XX minutes for all notebooks on the Nuvolos workspace provided by the course (no other
resource needed). The bootstrap notebooks (05 to 09b) take most of the time.

## 4. Repository

```
code/       notebooks 01–10, config.py, helpers.py, tests
data/raw/   FRED and ETF data (Datastream file to add, see section 2)
results/    saved results (CSV)
figures/    figures produced by the notebooks
paper/      tables and figures used in the paper
app/        Streamlit application
```

Generative AI tools were used for parts of the code and text. They are declared in Appendix D of the paper and in
the notebook headers.