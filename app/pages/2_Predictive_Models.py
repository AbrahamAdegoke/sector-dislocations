"""Model selection on validation and single test evaluation (notebook 05)."""
import streamlit as st

from utils import BLUE, ORANGE, MODEL_LABELS, bar_chart, ci_chart, line_chart, load, missing, page, plot, show_figure, table

page("Predictive Models", "Notebook 05 · selection on 2015-2019, frozen models evaluated once on 2020-2026")

metrics = load("test_metrics.csv", index_col=0)
if metrics is None:
    missing("results/test_metrics.csv")
    st.stop()

models = ["logit_size", "logit_no_shape", "logit_full", "rf_full"]
m = metrics.loc[models]
plot(ci_chart([MODEL_LABELS[x] for x in models], [("Test AUC", m["auc"], m["auc_ci_low"], m["auc_ci_high"], BLUE)],
              ref=0.5, title="Test AUC by model (95% block-bootstrap CI)", xtitle="ROC-AUC"))
table(metrics.rename(index=MODEL_LABELS)[["auc", "auc_ci_low", "auc_ci_high", "balanced_acc", "brier", "precision", "recall"]])

diffs = load("test_auc_differences.csv", index_col=0)
if diffs is not None:
    plot(ci_chart(list(diffs.index), [("AUC difference", diffs["auc_difference"], diffs["ci_low"], diffs["ci_high"], BLUE)],
                  ref=0, title="What each block of information adds (paired test AUC differences)",
                  xtitle="Difference in test AUC"))
    st.caption("Nominal 95% CIs, no multiplicity correction. The random forest advantage over the full logit is the "
               "only interval above zero; notebooks 07-08 show it is not stable across specifications.")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Settings chosen on validation")
    chosen = load("chosen_settings.csv", index_col=0)
    table(chosen.rename(index=MODEL_LABELS)) if chosen is not None else missing("results/chosen_settings.csv")
with c2:
    st.subheader("Every grid point (validation AUC)")
    sel = load("model_selection_validation.csv")
    table(sel, hide_index=True) if sel is not None else missing("results/model_selection_validation.csv")

c1, c2 = st.columns(2)
imp = load("rf_permutation_importance.csv", index_col=0)
with c1:
    if imp is not None:
        plot(bar_chart(list(imp.index), [("Drop in AUC", imp["mean"], BLUE)], "Random forest: permutation importance "
                       "(validation set)", xtitle="Drop in validation AUC", horizontal=True, height=480))
    else:
        missing("results/rf_permutation_importance.csv")
coef = load("logit_full_coefficients.csv", index_col=0)
with c2:
    if coef is not None:
        plot(bar_chart(list(coef.index), [("Coefficient", coef.iloc[:, 0], BLUE)], "Full logit: standardised coefficients",
                       xtitle="Coefficient (standardised features)", horizontal=True, height=480))
    else:
        missing("results/logit_full_coefficients.csv")
st.caption("Associations, not causal effects.")

by_year = load("test_by_year.csv")
if by_year is not None:
    plot(line_chart(by_year["year"].astype(str), [(MODEL_LABELS["logit_full"], by_year["auc_logit_full"], BLUE),
                                                  (MODEL_LABELS["rf_full"], by_year["auc_rf_full"], ORANGE)],
                    "Test AUC by year (31-61 events per year)", ytitle="ROC-AUC", ref=0.5))
by_sector = load("test_by_sector.csv")
if by_sector is not None:
    plot(bar_chart(list(by_sector["sector"].str.title()), [(MODEL_LABELS["logit_full"], by_sector["auc_logit_full"], BLUE),
                                                           (MODEL_LABELS["rf_full"], by_sector["auc_rf_full"], ORANGE)],
                   "Test AUC by sector (29-39 events per sector)", xtitle="ROC-AUC", horizontal=True, height=520))
st.caption("Year and sector breakdowns are descriptive: with so few events, their AUCs are very noisy.")

c1, c2 = st.columns(2)
with c1:
    show_figure("calibration_test.png", "Calibration on the test set")
with c2:
    show_figure("rf_partial_dependence.png", "Random forest: partial dependence on shock and VIX")
