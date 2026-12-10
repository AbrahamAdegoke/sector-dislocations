"""Exploratory market regimes of notebook 09."""
import plotly.graph_objects as go
import streamlit as st

from utils import BLUE, GRID, MUTED, ORANGE, SURFACE, TEXT, bar_chart, ci_chart, load, load_series, missing, page, \
    plot, regime_names, show_figure, style, table

page("Market Regimes", "Notebook 09 · exploratory: PCA and k-means fitted on 1991-2014 market data, then frozen")

profile = load("regimes_profile.csv", index_col=0)
if profile is None:
    missing("results/regimes_profile.csv")
    st.stop()
K = len(profile)
names = [f"{i} · {n}" for i, n in enumerate(regime_names(K))]

st.markdown("Nine daily market variables (returns, volatility, trend, VIX, dispersion, rates) are standardised, "
            "reduced by PCA (80% of variance) and clustered by k-means, all on training days only. Regimes are "
            "numbered by increasing average VIX. They are statistical groups, not necessarily economic regimes.")
show_figure("regimes_timeline.png", "Regime of each trading day (dashed lines: end of training and validation)")

c1, c2 = st.columns(2)
sil = load("regimes_silhouette.csv")
with c1:
    if sil is not None:
        plot(bar_chart([f"K = {k}" for k in sil["K"]], [("Silhouette", sil["silhouette"], BLUE)],
                       "Silhouette on training days (highest score kept)", ytitle="Silhouette score", height=320))
pca = load("regimes_pca.csv", index_col=0)
with c2:
    if pca is not None:
        load_m = pca.drop(index="explained_variance_ratio")
        ev = pca.loc["explained_variance_ratio"]
        fig = go.Figure(go.Heatmap(
            z=load_m.values, x=[f"{c} ({v:.0%})" for c, v in ev.items()], y=list(load_m.index), zmid=0,
            colorscale=[[0, ORANGE], [0.5, "#f2f2f2"], [1, BLUE]], text=load_m.round(2).values, texttemplate="%{text}",
            textfont=dict(color=TEXT, size=11), xgap=2, ygap=2, colorbar=dict(title="Loading", tickfont=dict(color=MUTED)),
            hovertemplate="%{y} on %{x}: %{z:.3f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        plot(style(fig, "PCA loadings (share of variance in brackets)", 380))

st.subheader("Average market conditions per regime (training days)")
variables = [c for c in profile.columns if not c.startswith(("share_days_", "events_"))]
table(profile[variables].set_axis(names), digits=3)

c1, c2 = st.columns(2)
periods = ["train", "val", "test"]
with c1:
    plot(bar_chart(names, [(p, 100 * profile[f"share_days_{p}"], color) for p, color in zip(periods, [BLUE, ORANGE, "#00b894"])],
                   "Share of trading days per regime", ytitle="% of days", fmt=".1f", height=340))
with c2:
    plot(bar_chart(names, [(p, profile[f"events_per_100_sessions_{p}"], color) for p, color in zip(periods, [BLUE, ORANGE, "#00b894"])],
                   "Dislocations per 100 trading days", ytitle="Events per 100 days", fmt=".1f", height=340))

rev = load("regimes_reversal.csv")
if rev is not None:
    st.subheader("Reversal share by regime")
    series = []
    for sample, color in [("train+val", BLUE), ("test", ORANGE)]:
        d = rev[rev["sample"] == sample].set_index("regime").reindex(range(K))
        series.append((sample, d["reversal_share"], d["ci_low"], d["ci_high"], color))
    plot(ci_chart(names, series, ref=0.5, title="Share of dislocations that reverse (95% CI)", xtitle="Reversal share"))
    table(rev, hide_index=True)

auc = load("regimes_auc_test.csv")
if auc is not None:
    st.subheader("Model accuracy by regime (test set)")
    plot(ci_chart(names, [("Logit (full)", auc["auc_logit_full"], auc["auc_logit_full_ci_low"], auc["auc_logit_full_ci_high"], BLUE),
                          ("Random forest", auc["auc_rf_full"], auc["auc_rf_full_ci_low"], auc["auc_rf_full_ci_high"], ORANGE)],
                  ref=0.5, title="Test AUC by regime (95% CI)", xtitle="ROC-AUC"))
    table(auc, hide_index=True)
    st.caption("min_detectable_auc_iid: smallest AUC detectable with 80% power given each regime's class counts; "
               "a value above 1 means that power is not attainable.")

base = load_series("regimes_baseline.csv")
if base is not None:
    st.subheader("Does the regime alone predict reversals?")
    c = st.columns(3)
    c[0].metric("Test AUC · regime-only baseline", f"{base['auc_regime']:.3f}",
                help=f"95% CI [{base['auc_ci_low']:.3f}; {base['auc_ci_high']:.3f}]")
    c[1].metric("Brier · regime-only baseline", f"{base['brier_regime']:.3f}")
    c[2].metric("Brier · naive baseline", f"{base['brier_naive']:.3f}")
    st.caption(f"95% CI of the regime-only AUC: [{base['auc_ci_low']:.3f}; {base['auc_ci_high']:.3f}]. "
               "Descriptive only: no formal test, no multiplicity correction.")
