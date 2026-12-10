"""Backtest (notebook 06) and robustness variants R1-R4 (notebook 07)."""
import streamlit as st

from utils import AQUA, BLUE, ORANGE, bar_chart, ci_chart, load, load_series, missing, page, plot, show_figure, table

page("Economic Value & Robustness", "Notebooks 06-07 · idealised backtest with costs, four sensitivity variants")
tab_bt, tab_rob, tab_etf = st.tabs(["Backtest (indices)", "Robustness R1-R3", "R4: ETFs vs indices"])

with tab_bt:
    st.markdown("Trade every dislocation in the reversal direction (**naive**) or only when the random forest probability "
                "exceeds its validation threshold (**filtered**). Sector vs market, fixed quantities, 1/9 of equity per "
                "trade, 20-day holding period, costs on entry and exit. Financing and borrowing costs are ignored.")
    bt = load("backtest_results.csv")
    if bt is None:
        missing("results/backtest_results.csv")
    else:
        hedge = st.radio("Hedge", sorted(bt["hedge"].unique(), reverse=True), horizontal=True, key="bt_hedge")
        d = bt[bt["hedge"] == hedge]
        costs = sorted(d["cost_bps"].unique())
        series = [(rule, [100 * d[(d["rule"] == rule) & (d["cost_bps"] == c)]["ann_return"].iloc[0] for c in costs], color)
                  for rule, color in [("naive", BLUE), ("filtered", ORANGE)]]
        plot(bar_chart([f"{c} bp" for c in costs], series, f"Annualised return by transaction cost ({hedge} hedge)",
                       xtitle="Cost per side", ytitle="Annualised return (%)", fmt=".2f"))
        table(d.set_index(["rule", "cost_bps"]).drop(columns="hedge"), digits=4)
        fv = load_series("backtest_filter_value.csv")
        if fv is not None:
            st.metric("Filtered minus naive (beta hedge, 5 bp), annualised", f"{100 * fv['ann_return_difference']:+.2f}%",
                      help=f"95% block-bootstrap CI [{100 * fv['ci_low']:.2f}%; {100 * fv['ci_high']:.2f}%]")
            st.caption(f"95% CI [{100 * fv['ci_low']:.2f}%; {100 * fv['ci_high']:.2f}%]. The filtered strategy trades less: "
                       "differences in returns may reflect lower exposure and transaction costs, rather than predictive "
                       "value alone.")
        show_figure("backtest_test.png", "Value of 1 invested on the test period, beta hedge, 5 bp")

with tab_rob:
    st.markdown("Each variant changes **one** assumption and re-selects the models on validation: "
                "**R1** |Z| > 2; **R2** simple relative returns (no beta, no alpha); **R3** target = half of the gap "
                "closes. The primary conclusion is consistent with a variant if both AUC intervals include 0.5.")
    rob = load("robustness_variants.csv", index_col=0)
    if rob is None:
        missing("results/robustness_variants.csv")
    else:
        labels = [f"{s} (n = {int(n)})" for s, n in zip(rob.index, rob["n_test"])]
        plot(ci_chart(labels, [("Logit (full)", rob["auc_logit_full"], rob["auc_logit_full_ci_low"], rob["auc_logit_full_ci_high"], BLUE),
                               ("Random forest", rob["auc_rf_full"], rob["auc_rf_full_ci_low"], rob["auc_rf_full_ci_high"], ORANGE)],
                      ref=0.5, title="Test AUC by specification (95% CI)", xtitle="ROC-AUC"))
        plot(ci_chart(labels, [("RF - logit", rob["rf_minus_logit"], rob["rf_minus_logit_ci_low"], rob["rf_minus_logit_ci_high"], BLUE)],
                      ref=0, title="Random forest minus full logit, by specification", xtitle="Difference in test AUC"))
        table(rob)
        detail = load("robustness_all_models.csv")
        if detail is not None:
            with st.expander("All models in every variant"):
                table(detail, hide_index=True)

with tab_etf:
    st.markdown("Same frozen signals and threshold, traded with SPY and the Select Sector SPDR ETFs instead of indices, "
                "on the same events and period. Differences reflect tracking, fees and composition, not the model.")
    r4 = load("robustness_r4_backtest.csv")
    if r4 is None:
        missing("results/robustness_r4_backtest.csv")
    else:
        main = r4[r4["rule"] != "filtered - naive"]
        c1, c2 = st.columns(2)
        hedge = c1.radio("Hedge", sorted(main["hedge"].unique(), reverse=True), horizontal=True, key="r4_hedge")
        cost = c2.radio("Cost per side (bp)", sorted(main["cost_bps"].unique()), index=1, horizontal=True, key="r4_cost")
        d = main[(main["hedge"] == hedge) & (main["cost_bps"] == cost)]
        series = [(inst, [100 * d[(d["instrument"] == inst) & (d["rule"] == rule)]["ann_return"].iloc[0]
                          for rule in ["naive", "filtered"]], color) for inst, color in [("index", BLUE), ("etf", AQUA)]]
        plot(bar_chart(["naive", "filtered"], series, f"Annualised return, indices vs ETFs ({hedge} hedge, {cost} bp)",
                       ytitle="Annualised return (%)", fmt=".2f"))
        table(d.set_index(["instrument", "rule"]).drop(columns=["hedge", "cost_bps", "ci_low", "ci_high"], errors="ignore"), digits=4)
        fv = r4[r4["rule"] == "filtered - naive"].set_index("instrument")
        if len(fv):
            st.caption("Filtered minus naive (beta hedge, 5 bp): " + "; ".join(
                f"{i}: {100 * r['ann_return']:+.2f}% [{100 * r['ci_low']:.2f}%; {100 * r['ci_high']:.2f}%]" for i, r in fv.iterrows()))
