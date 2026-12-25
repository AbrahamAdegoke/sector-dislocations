# Predicting Reversal in U.S. Equity Sector Dislocations

Abraham Adegoke · Master in Finance, HEC Lausanne, University of Lausanne  
Advanced Data Analytics · Fall 2026

When a sector moves unusually far from its historical relationship with the S&P 500, can we predict whether it will reverse over the next 20 trading days?

I study nine U.S. sectors using daily data from September 1989 to October 2026. The analysis identifies 1,501 dislocations. After excluding events whose outcomes are unavailable or cross sample boundaries, 970 events remain for training, 217 for validation and 299 for testing.

**Main finding.** The random forest selected on validation achieved a test AUC of 0.528 (95% quarterly block-bootstrap interval 0.456–0.594). I found no reliable evidence that the models could predict reversals out of sample. Both the unfiltered and model-filtered strategies lost money before transaction costs.
## Explore the results

- [Research paper (PDF)](paper.pdf)
- [Video presentation](recording.mp4)
- [Interactive dashboard](https://sector-dislocations.streamlit.app)
- [Model performance](results/test_metrics.csv)
- [Backtest results](results/backtest_results.csv)
- [Robustness checks](results/robustness_variants.csv)

The interactive dashboard uses the saved results and can be
explored without running the notebooks. To reproduce the full
analysis, follow the instructions below.

The dashboard reads saved results. To regenerate the paper's tables and figures from the saved CSV files and charts, run [notebook 10](code/10_paper_tables.ipynb) after setup. To rebuild the intermediate data and refit the models, run all 11 notebooks in the order below.

## Setup

Use Python 3.12. In a terminal at the repository root, install the project dependencies in the same Python environment as the notebook kernel.

```bash
python -m pip install -r requirements.txt
python -m pip install jinja2 ipython
```

Use the Jupyter environment provided by Nuvolos. For a local setup without Jupyter, install it with `python -m pip install jupyterlab` and start it with `python -m jupyter lab`.

**Estimated runtime:** Approximately 6 minutes for the complete
analysis and an additional 2 minutes for the automated tests,
based on a reproduction run from a fresh copy of the repository.
Execution time may vary depending on the computing environment.
No GPU or additional computing resources are required.

## Data

All raw data required to reproduce the analysis are available in the
[data/raw](data/raw/) directory. No additional download is required.

| File | Source | Description |
|---|---|---|
| [ada_data.xlsx](data/raw/ada_data.xlsx) | Refinitiv Datastream | S&P 500 and nine sector total-return indices, VIX and effective federal funds rate |
| [fred_rates.csv](data/raw/fred_rates.csv) | FRED | 2-year and 10-year US Treasury yields |
| [etf_prices.csv](data/raw/etf_prices.csv) | Yahoo Finance | Adjusted ETF prices for robustness check R4 |

The main sample covers daily observations from 11 September 1989 to
5 October 2026. Datastream data were obtained through the University
of Lausanne's institutional subscription. All rights remain with
the respective data providers.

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

### Reproducing the paper tables

After running notebook 10, execute the following command from
the repository root to reproduce the six tables presented
in the research paper.

```bash
python paper/generate_tables.py --root .
```

The script reads the saved results and checks that the numerical
values match those reported in the paper using
`paper/table_layout.json`. Table A1 contains the definitions
of the predictive features stored in the same file.

### Reproduction checks

The following results can be used to verify that the analysis
has been reproduced correctly.

| Indicator | Expected result |
|---|---:|
| NYSE trading days | 9,335 |
| Dislocations (threshold 1.5) | 1,501 |
| Dislocations (threshold 2.0) | 852 |
| Events after sample filtering | 1,486 |
| Training events | 970 |
| Validation events | 217 |
| Test events | 299 |
| Random forest test AUC | 0.528 |

The test period starts in 2020. Notebooks 08, 09 and 09b
revisit this period for exploratory analysis.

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
