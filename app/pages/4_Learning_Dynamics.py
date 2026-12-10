"""Exploratory analyses of notebook 08."""
import streamlit as st

from utils import AQUA, BLUE, GRAY, ORANGE, MODEL_LABELS, ci_chart, line_chart, load, load_series, missing, page, plot, table

page("Learning Dynamics", "Notebook 08 · exploratory: the test set had already been seen, nothing here replaces "
                          "the primary analysis")

power = load_series("learning_power.csv")
if power is not None:
    st.subheader("How large an effect could the test detect?")
    c = st.columns(4)
    c[0].metric("Test events", f"{int(power['n_test'])}")
    c[1].metric("Min. detectable AUC (independent)", f"{power['min_detectable_auc_iid']:.3f}")
    c[2].metric("Min. detectable AUC (dependence)", f"{power['min_detectable_auc_dependence']:.3f}")
    c[3].metric("Observed AUC (random forest)", f"{power['observed_auc_rf_full']:.3f}")
    st.caption("Hanley-McNeil approximation, one-sided 5% test, 80% power; the dependence correction uses the ratio of "
               "block to iid bootstrap variances and is approximate.")

inf = load("learning_inference.csv", index_col=0)
if inf is None:
    missing("results/learning_inference.csv")
else:
    st.subheader("Seven pre-specified comparisons, Holm-corrected")
    plot(ci_chart(list(inf.index), [("AUC difference", inf["auc_difference"], inf["ci_low"], inf["ci_high"], BLUE)],
                  ref=0, title="Test AUC differences (nominal 95% CI)", xtitle="Difference in test AUC"))
    table(inf[["auc_difference", "ci_low", "ci_high", "p_value", "p_holm", "reject_holm"]])

abl = load("learning_ablation_models.csv", index_col=0)
if abl is not None:
    st.subheader("Ablation of shock and sign-oriented interactions")
    m = abl.drop(index="naive", errors="ignore")
    plot(ci_chart([MODEL_LABELS.get(x, x) for x in m.index],
                  [("Test AUC", m["auc"], m["auc_ci_low"], m["auc_ci_high"], BLUE)], ref=0.5,
                  title="Test AUC (95% CI)", xtitle="ROC-AUC"))
    st.warning("The oriented logit is exploratory. Its gain is not statistically significant after Holm correction and "
               "is substantially attenuated when using relative returns. This suggests sensitivity to the abnormal-return "
               "definition, but does not establish a mechanical artefact.")
    ctrl = load("learning_a3_control.csv", index_col=0)
    if ctrl is not None:
        with st.expander("Control on relative returns (no alpha)"):
            table(ctrl)

st.subheader("Training windows")
wy = load("learning_windows_by_year.csv")
if wy is not None:
    model = st.radio("Model", ["rf_full", "logit_full"], format_func=MODEL_LABELS.get, horizontal=True, key="win")
    plot(line_chart(wy["year"].astype(str), [(w.title(), wy[f"{model}_{w}"], color) for w, color in
                                              [("static", GRAY), ("expanding", BLUE), ("rolling", ORANGE)]],
                    f"Test AUC by year and training window ({MODEL_LABELS[model]})", ytitle="ROC-AUC", ref=0.5))
else:
    missing("results/learning_windows_by_year.csv")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Hyperparameter stability (temporal CV)")
    cv = load("learning_cv_stability.csv")
    if cv is not None:
        table(cv, hide_index=True)
    else:
        missing("results/learning_cv_stability.csv")
with c2:
    st.subheader("Learning curves")
    curves = load("learning_curves.csv")
    if curves is not None:
        model = st.radio("Model", ["rf_full", "logit_full"], format_func=MODEL_LABELS.get, horizontal=True, key="lc")
        d = curves[curves["model"] == model]
        plot(line_chart(d["n_train"], [("Train", d["auc_train"], GRAY), ("Validation", d["auc_validation"], BLUE),
                                       ("Test", d["auc_test"], ORANGE)],
                        f"AUC vs number of training events ({MODEL_LABELS[model]})", xtitle="Most recent training events",
                        ytitle="ROC-AUC", ref=0.5))
        st.caption("History depth and market regimes change together with sample size.")
    else:
        missing("results/learning_curves.csv")
