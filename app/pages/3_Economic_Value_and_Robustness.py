"""Backtest (notebook 06) and robustness variants R1-R4 (notebook 07)."""
import streamlit as st

from utils import *

page("Economic Value & Robustness", "Notebooks 06-07 · idealised backtest with costs, four sensitivity variants", "02 / ECONOMIC VALUE")
finding("The primary reversal strategies have negative returns after costs. The filtered strategy trades less, but the incremental return is not established and exposure differs.")
tab_bt, tab_rob, tab_etf = st.tabs(["Backtest (indices)", "Robustness R1-R3", "R4: ETFs vs indices"])

with tab_bt:
    st.markdown("Trade every dislocation in the reversal direction (**naive**) or only when the random forest probability "
                "meets its validation threshold (**filtered**). Sector vs market, fixed quantities, 1/9 of equity per "
                "trade, 20-day holding period, costs on entry and exit. Financing and borrowing costs are ignored.")
    bt = load("backtest_results.csv")
    if bt is None:
        missing("results/backtest_results.csv")
    else:
        hedge = st.radio("Hedge", sorted(bt["hedge"].unique(), reverse=True), horizontal=True, key="bt_hedge")
        d = bt[bt["hedge"] == hedge]
        costs = sorted(d["cost_bps"].unique())
        cost_view = st.selectbox("Cost for headline comparison (bp per side)", costs, index=costs.index(5) if 5 in costs else 0)
        headline = d[d["cost_bps"] == cost_view].set_index("rule")
        c = st.columns(4)
        c[0].metric("Naive annualised return", f"{headline.loc['naive', 'ann_return']:.2%}")
        c[1].metric("Filtered annualised return", f"{headline.loc['filtered', 'ann_return']:.2%}")
        c[2].metric("Naive trades", int(headline.loc['naive', 'n_trades']))
        c[3].metric("Filtered trades", int(headline.loc['filtered', 'n_trades']))
        series = [(rule, [100 * d[(d["rule"] == rule) & (d["cost_bps"] == c)]["ann_return"].iloc[0] for c in costs], color)
                  for rule, color in [("naive", GRAY), ("filtered", ORANGE)]]
        plot(bar_chart([f"{c} bp" for c in costs], series, f"Annualised return by transaction cost ({hedge} hedge)",
                       xtitle="Cost per side", ytitle="Annualised return (%)", fmt=".2f"))
        cols = ["ann_return", "cagr", "ann_vol", "sharpe", "max_drawdown", "total_return", "n_trades", "hit_rate"]
        table(headline[[x for x in cols if x in headline]], digits=4)
        with st.expander("All cost scenarios and portfolio metrics"):
            table(d.set_index(["rule", "cost_bps"]).drop(columns="hedge"), digits=4)
        fv = load_series("backtest_filter_value.csv")
        if fv is not None:
            st.metric("Filtered minus naive (beta hedge, 5 bp), annualised", f"{100 * fv['ann_return_difference']:+.2f}%",
                      help=f"95% block-bootstrap CI [{100 * fv['ci_low']:.2f}%; {100 * fv['ci_high']:.2f}%]")
            st.caption(f"95% CI [{100 * fv['ci_low']:.2f}%; {100 * fv['ci_high']:.2f}%]. The filtered strategy trades less; differences may reflect lower exposure and transaction costs rather than predictive value alone.")
        section("Primary equity path (fixed specification)")
        show_figure("backtest_test.png", "Value of 1 invested on the test period, beta hedge, 5 bp per side; independent of the selectors above")

with tab_rob:
    st.markdown("Each variant changes **one** assumption and re-selects the models on validation: "
                "**R1** |Z| > 2; **R2** simple relative returns (no beta, no alpha); **R3** target = reversal of at least half the initial CAR, oriented by its sign. Intervals including 0.5 do not establish absence of a signal.")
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
        with st.expander("Detailed robustness results"):
            table(rob)
        detail = load("robustness_all_models.csv")
        if detail is not None:
            with st.expander("All models in every variant"):
                table(detail, hide_index=True)

with tab_etf:
    st.markdown("Same frozen signals and threshold, traded with SPY and the Select Sector SPDR ETFs instead of indices, "
                "on the same events and period. Differences can reflect tracking, fees and composition; signals are held fixed.")
    r4 = load("robustness_r4_backtest.csv")
    if r4 is None:
        missing("results/robustness_r4_backtest.csv")
    else:
        main = r4[r4["rule"] != "filtered - naive"]
        c1, c2 = st.columns(2)
        hedge = c1.radio("Hedge", sorted(main["hedge"].unique(), reverse=True), horizontal=True, key="r4_hedge")
        cost = c2.radio("Cost per side (bp)", sorted(main["cost_bps"].unique()), index=1 if len(main["cost_bps"].unique())>1 else 0, horizontal=True, key="r4_cost")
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

footer()
