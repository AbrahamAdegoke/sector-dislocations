"""Sector Dislocations: interactive presentation of the results (entry point of the Streamlit app)."""
import streamlit as st

from utils import BLUE, GRAY, ORANGE, MODEL_LABELS, ci_chart, load, load_series, page, plot

page("Predicting Reversal in U.S. Equity Sector Dislocations",
     "Advanced Data Analytics 2026 · HEC Lausanne · 9 S&P 500 sectors, 1991-2026 · results from notebooks 01-09")

st.markdown("""
**Question.** When an S&P 500 sector moves unusually far from the market, does the gap reverse or persist,
and can information available on the event date predict which, out of sample?
""")

split = load("dataset_split.csv", index_col=0)
metrics = load("test_metrics.csv", index_col=0)
power = load_series("learning_power.csv")
inference = load("learning_inference.csv", index_col=0)

c = st.columns(4)
c[0].metric("Sectors", "9")
c[1].metric("Dislocation events", f"{int(split['n'].sum()):,}" if split is not None else "n/a")
c[2].metric("Out-of-sample events (2020-2026)", f"{int(split.loc['test', 'n'])}" if split is not None else "n/a")
c[3].metric("Horizon (trading days)", "20")

if metrics is not None:
    c = st.columns(4)
    for col, m in zip(c[:3], ["naive", "logit_full", "rf_full"]):
        col.metric(f"Test AUC · {MODEL_LABELS[m]}", f"{metrics.loc[m, 'auc']:.3f}")
    if power is not None:
        c[3].metric("Min. detectable AUC", f"{power['min_detectable_auc_dependence']:.3f}")

    models = ["logit_size", "logit_no_shape", "logit_full", "rf_full"]
    m = metrics.loc[models]
    plot(ci_chart([MODEL_LABELS[x] for x in models],
                  [("Test AUC", m["auc"], m["auc_ci_low"], m["auc_ci_high"], BLUE)],
                  ref=0.5, title="Test AUC with 95% block-bootstrap CI (dashed line: no discrimination)",
                  xtitle="ROC-AUC on 2020-2026 events"))

st.subheader("Conclusion")
st.info("We did not establish a stable predictive signal with the methods studied. The test AUC of every model "
        "has a 95% confidence interval that includes 0.5, the simple trading strategy loses money after costs, "
        + (f"and none of the {len(inference)} exploratory comparisons of notebook 08 is significant after Holm "
           f"correction ({int(inference['reject_holm'].sum())} rejected). " if inference is not None else "")
        + "With about 300 test events, only AUC values above roughly 0.58 could be detected with 80% power, "
          "so small effects cannot be ruled out.")

st.subheader("How to read this app")
st.markdown("""
| Page | Content |
|---|---|
| **Dislocations & Event Study** | How dislocations are defined and what happens on average after them (training period) |
| **Predictive Models** | Logistic regressions and random forest, selected on 2015-2019 and evaluated once on 2020-2026 |
| **Economic Value & Robustness** | Index-based backtest with costs, and four robustness variants (R1-R4) |
| **Learning Dynamics** | Exploratory: power, ablation, interactions, training windows, temporal CV, learning curves |
| **Market Regimes** | Exploratory: PCA and k-means regimes fitted on 1991-2014, reversal and accuracy by regime |
""")
st.caption("Data: Datastream total-return indices (licensed, not distributed) and FRED rates. The app only shows "
           "aggregated results. Notebooks 07-09 are sensitivity and exploratory analyses; the primary analysis is "
           "notebooks 04-06. Code written with the help of AI tools (Claude, ChatGPT), as declared in the report.")
