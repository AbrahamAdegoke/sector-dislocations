"""Functions shared by several notebooks. Every rolling estimate uses past data only."""
import numpy as np
import pandas as pd


def load_panel(path):
    """Clean daily panel saved by 01_get_data."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def log_returns(prices):
    """Daily log returns."""
    return np.log(prices).diff()


def rolling_beta_alpha(r, rm, window):
    """Alpha and beta of each sector on the market, estimated on the previous `window` days.

    shift(1): the estimate used on day t only contains returns up to t-1.
    """
    beta = r.rolling(window).cov(rm).div(rm.rolling(window).var(), axis=0)
    alpha = r.rolling(window).mean() - beta.mul(rm.rolling(window).mean(), axis=0)
    return beta.shift(1), alpha.shift(1)


def abnormal_returns(r, rm, beta, alpha):
    """Return beyond what the sector's usual exposure to the market explains."""
    return r - alpha - beta.mul(rm, axis=0)


def zscore(x, car_window, z_window):
    """Cumulative return over `car_window` days, standardised by its own previous `z_window` values.

    Returns (z, car). Mean and std are shifted by one day: past data only.
    """
    car = x.rolling(car_window).sum()
    mu = car.rolling(z_window).mean().shift(1)
    sd = car.rolling(z_window).std().shift(1)
    return (car - mu) / sd.replace(0, np.nan), car


def shock_measure(x, window):
    """Share of the move coming from its largest day: max|x| / sum|x| over `window` days.

    Between 1/window (gradual drift) and 1 (single-day shock).
    """
    a = x.abs()
    return a.rolling(window).max() / a.rolling(window).sum().replace(0, np.nan)


def first_crossings(z, threshold, cooldown):
    """Event table: first day |Z| crosses `threshold`, at least `cooldown` trading days
    after the previous event of the same sector.

    Returns one row per event: sector, date, z, sign (+1 outperformance, -1 underperformance).
    """
    rows = []
    for sector in z.columns:
        zs = z[sector]                          # no dropna: positions count real trading days
        above = (zs.abs() > threshold).to_numpy()
        starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])
        last = None
        for pos in starts:
            if last is None or pos - last >= cooldown:
                rows.append((sector, zs.index[pos], zs.iloc[pos]))
                last = pos
    events = pd.DataFrame(rows, columns=["sector", "date", "z"])
    events["sign"] = np.sign(events["z"].astype(float)).astype(int)
    return events.sort_values(["date", "sector"]).reset_index(drop=True)


def future_car(x, events, horizon):
    """Cumulative return of each event's sector from day t+2 to day t+1+horizon.

    Same window as the backtest holding period (entry at the close of t+1).
    Adds two columns: fut_car_<h> and label_end_<h> (date the target becomes known).
    """
    # rolling sum ending at t+1+horizon covers t+2 ... t+1+horizon; a missing day gives NaN
    fut = x.rolling(horizon).sum().shift(-(1 + horizon))
    end = pd.Series(x.index, index=x.index).shift(-(1 + horizon))
    out = events.copy()
    out[f"fut_car_{horizon}"] = [fut.at[d, s] for s, d in zip(out["sector"], out["date"])]
    out[f"label_end_{horizon}"] = end.loc[out["date"]].to_numpy()
    return out


def chrono_split(events, train_end, val_end, label_end_col):
    """Assign train / val / test by event date, then purge events whose target
    is only known after the end of their period (no target crosses into the next period)."""
    out = events.copy()
    d, end = out["date"], out[label_end_col]
    train_end, val_end = pd.Timestamp(train_end), pd.Timestamp(val_end)
    out["split"] = np.select([d <= train_end, d <= val_end], ["train", "val"], default="test")
    crosses = ((out["split"] == "train") & (end > train_end)) | \
              ((out["split"] == "val") & (end > val_end)) | end.isna()
    return out[~crosses].reset_index(drop=True)


def block_bootstrap_ci(df, stat_fn, freq="Q", n_boot=1000, seed=42, level=0.95):
    """Confidence interval of stat_fn(df) by resampling whole calendar blocks of events
    (nearby events are dependent, so they are kept together)."""
    assert df["date"].notna().all(), "Missing dates: blocks would differ from groupby"
    codes = df["date"].dt.to_period(freq).to_numpy()
    blocks = [np.flatnonzero(codes == k) for k in sorted(pd.unique(codes))]
    rng = np.random.default_rng(seed)
    stats = [stat_fn(df.iloc[np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])])
             for _ in range(n_boot)]
    tail = 100 * (1 - level) / 2
    return np.nanpercentile(stats, [tail, 100 - tail])


# =====================================================================================
# Dataset (notebook 04): features and targets at the event date
# =====================================================================================

def feature_panels(df, ar, beta, market, sectors, car_window):
    """Features as date x sector panels (sector-specific) and a date-indexed table (market-wide).
    Every rolling window ends on the day itself. VIX and rates are lagged by one day:
    a conservative choice, as their official values are published after the equity close.
    The Fed Funds rate is not used: its value for day t is only published on day t+1."""
    r = log_returns(df[sectors])
    rm = log_returns(df[market])
    rel = r.sub(rm, axis=0)

    sector = {
        "shock": shock_measure(ar, car_window),
        "sector_vol_20d": r.rolling(20).std() * np.sqrt(252),
        "beta": beta,
        "rel_mom_12_1": rel.rolling(231).sum().shift(21),     # 12-month relative return, last month skipped
    }
    market_feats = pd.DataFrame({
        "mkt_ret_20d": rm.rolling(20).sum(),
        "mkt_vol_20d": rm.rolling(20).std() * np.sqrt(252),
        "mkt_above_ma200": (df[market] > df[market].rolling(200).mean()).astype(float),
        "vix": df["VIX"].shift(1),
        "vix_chg_20d": df["VIX"].diff(20).shift(1),
        "dispersion_20d": rel.rolling(20).sum().std(axis=1),  # cross-sectional spread of sector moves
        "dgs2": df["DGS2"].shift(1),
        "slope": df["SLOPE_10Y_2Y"].shift(1),
        "slope_chg_20d": df["SLOPE_10Y_2Y"].diff(20).shift(1),
    }, index=df.index)
    return sector, market_feats


def features_at(events, sector, market_feats):
    """Collect the features of each event on its own date."""
    out = events[["sector", "date", "z", "sign"]].copy()
    out["abs_z"] = out["z"].abs()
    for name, panel in sector.items():
        out[name] = [panel.at[d, s] for s, d in zip(out["sector"], out["date"])]
    return out.join(market_feats, on="date")


def build_dataset(df, ar, beta, z, car, market, sectors, car_window, threshold, cooldown, horizon,
                  train_end, val_end):
    """Events (first crossings of |Z| > threshold with the given cooldown), their features at the
    event date, the targets over t+2 ... t+1+horizon, and the chronological split with purging.
    Returns (events, data before purging, dataset after purging).
      y      : 1 if the abnormal return over the window has the opposite sign of Z (reversal)
      y_half : 1 if at least half of the initial CAR is recovered (oriented by the sign of the CAR)"""
    events = first_crossings(z, threshold, cooldown)
    events["car"] = [car.at[d, s] for s, d in zip(events["sector"], events["date"])]

    sector, market_feats = feature_panels(df, ar, beta, market, sectors, car_window)
    data = features_at(events, sector, market_feats)

    target = future_car(ar, events, horizon)
    fut = target[f"fut_car_{horizon}"]
    rev = -target["sign"] * fut
    data["rev"] = rev
    data["y"] = (rev > 0).astype(float)
    rev_car = -np.sign(target["car"]) * fut
    data["y_half"] = (rev_car >= 0.5 * target["car"].abs()).astype(float)
    data.loc[target["car"] == 0, "y_half"] = np.nan
    data[f"label_end_{horizon}"] = target[f"label_end_{horizon}"]
    data.loc[fut.isna(), ["rev", "y", "y_half"]] = np.nan     # target unknown at the end of the sample

    dataset = chrono_split(data, train_end, val_end, f"label_end_{horizon}")
    dataset["y"] = dataset["y"].astype(int)
    return events, data, dataset


# =====================================================================================
# Models (notebook 05): selection on validation, single evaluation on test
# =====================================================================================

def model_grids(c_grid, depth_grid, leaf_grid):
    """Hyperparameter grids of the two model families."""
    return {"logit": [{"C": c} for c in c_grid],
            "rf": [{"max_depth": d, "min_samples_leaf": l} for d in depth_grid for l in leaf_grid]}


def make_model(kind, params, seed, n_estimators):
    """Standardised L2 logistic regression, or random forest."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=2000))
    return RandomForestClassifier(n_estimators=n_estimators, max_features="sqrt",
                                  random_state=seed, n_jobs=-1, **params)


def best_threshold(y, p):
    """Decision threshold maximising balanced accuracy (chosen on the validation set)."""
    from sklearn.metrics import balanced_accuracy_score
    candidates = np.unique(np.r_[0.5, np.quantile(p, np.linspace(0.05, 0.95, 19))])
    return float(max(candidates, key=lambda t: balanced_accuracy_score(y, (p >= t).astype(int))))


def safe_auc(y, p):
    """ROC-AUC; a constant prediction gives 0.5. Undefined only if a single class is present."""
    from sklearn.metrics import roc_auc_score
    return np.nan if len(np.unique(y)) < 2 else roc_auc_score(y, p)


def classification_metrics(y, p, threshold):
    """AUC, balanced accuracy, Brier score, precision, recall and confusion counts."""
    from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, precision_score,
                                 recall_score, confusion_matrix)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"auc": safe_auc(y, p), "balanced_acc": balanced_accuracy_score(y, yhat),
            "brier": brier_score_loss(y, p), "precision": precision_score(y, yhat, zero_division=0),
            "recall": recall_score(y, yhat, zero_division=0), "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def select_models(train, val, specs, grids, target, seed, n_estimators):
    """For each specification, fit every grid point on train and keep the best validation AUC.
    Returns (chosen settings and thresholds, models fitted on train, full selection table)."""
    from sklearn.metrics import roc_auc_score
    rows, chosen, train_fits = [], {}, {}
    for name, (kind, cols) in specs.items():
        best = None
        for params in grids[kind]:
            m = make_model(kind, params, seed, n_estimators).fit(train[cols], train[target])
            p = m.predict_proba(val[cols])[:, 1]
            auc = roc_auc_score(val[target], p)
            rows.append({"model": name, **params, "val_auc": auc})
            if best is None or auc > best["val_auc"]:
                best = {"params": params, "val_auc": auc, "p": p, "model": m}
        chosen[name] = {"params": best["params"], "val_auc": best["val_auc"],
                        "threshold": best_threshold(val[target].to_numpy(), best["p"])}
        train_fits[name] = best["model"]
    return chosen, train_fits, pd.DataFrame(rows)


def fit_and_predict(trainval, test, specs, chosen, target, seed, n_estimators):
    """Refit each specification on train + validation with its chosen settings (frozen models),
    and predict the test events once. The naive model predicts the train + validation base rate."""
    final = {name: make_model(kind, chosen[name]["params"], seed, n_estimators)
             .fit(trainval[cols], trainval[target]) for name, (kind, cols) in specs.items()}
    preds = test[["date", "sector", "z", "sign"]].copy()
    preds["y"] = test[target].to_numpy()
    preds["p_naive"] = trainval[target].mean()
    for name, (kind, cols) in specs.items():
        preds[f"p_{name}"] = final[name].predict_proba(test[cols])[:, 1]
    return final, preds


def evaluate_predictions(preds, names, thresholds, freq, n_boot, seed):
    """Test metrics of each model, with block-bootstrap intervals of the AUC."""
    table = pd.DataFrame({n: classification_metrics(preds["y"].to_numpy(), preds[f"p_{n}"].to_numpy(),
                                                    thresholds[n]) for n in names}).T
    for n in names:
        if n == "naive":
            continue
        lo, hi = block_bootstrap_ci(preds, lambda d, n=n: safe_auc(d["y"], d[f"p_{n}"]),
                                    freq=freq, n_boot=n_boot, seed=seed)
        table.loc[n, "auc_ci_low"], table.loc[n, "auc_ci_high"] = lo, hi
    return table


def auc_differences(preds, comparisons, freq, n_boot, seed):
    """Test AUC differences between paired models, with block-bootstrap intervals."""
    rows = []
    for label, (a, b) in comparisons.items():
        stat = lambda d, a=a, b=b: safe_auc(d["y"], d[f"p_{a}"]) - safe_auc(d["y"], d[f"p_{b}"])
        lo, hi = block_bootstrap_ci(preds, stat, freq=freq, n_boot=n_boot, seed=seed)
        rows.append({"comparison": label, "auc_difference": stat(preds), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).set_index("comparison")


# =====================================================================================
# Backtest (notebook 06): fixed quantities, exact cost accounting
# =====================================================================================

def trade_path(prices, t, horizon, market, hedge):
    """Fixed-quantity long-short trade, per unit of initial gross notional. `t["pos"]` is the
    position of the signal date in `prices.index`; entry at the close of t+1, exit at t+1+horizon.
    Returns daily P&L over t+2 ... t+1+horizon and the gross notional liquidated at exit."""
    entry = t["pos"] + 1
    b = t["beta"] if hedge == "beta" else 1.0
    w_sector = -t["sign"] / (1 + abs(b))          # bet on the reversal of the sector's move
    w_market = t["sign"] * b / (1 + abs(b))
    levels = prices[[t["sector"], market]].iloc[entry:entry + horizon + 1]
    rel = levels / levels.iloc[0]                 # value of 1 unit bought at entry
    pnl = w_sector * rel[t["sector"]].diff().iloc[1:] + w_market * rel[market].diff().iloc[1:]
    exit_gross = abs(w_sector) * rel[t["sector"]].iloc[-1] + abs(w_market) * rel[market].iloc[-1]
    return pnl, exit_gross


def backtest(prices, trades, horizon, market, n_slots, hedge, cost_bps, dates):
    """Daily portfolio accounting over `dates`. Order on each close: mark open positions to market,
    close those that end (exit cost), open new ones with 1/n_slots of current equity (entry cost)."""
    idx, cost = prices.index, cost_bps / 1e4
    opens = {}
    for _, t in trades.iterrows():
        opens.setdefault(idx[t["pos"] + 1], []).append(t)

    equity, prev = 1.0, 1.0
    live, trade_net = [], []
    daily = pd.Series(0.0, index=dates)
    active_slots = pd.Series(0, index=dates)
    for d in dates:
        for p in live:                                         # 1. mark to market
            equity += p["notional"] * p["pnl"].get(d, 0.0)
        still = []
        for p in live:                                         # 2. close at today's close
            if d == p["exit"]:
                exit_cost = cost * p["notional"] * p["exit_gross"]
                equity -= exit_cost
                trade_net.append((p["notional"] * p["pnl"].sum() - p["entry_cost"] - exit_cost)
                                 / p["notional"])
            else:
                still.append(p)
        live = still
        notional = equity / n_slots                            # 3. open at today's close
        for t in opens.get(d, []):
            pnl, exit_gross = trade_path(prices, t, horizon, market, hedge)
            live.append({"notional": notional, "pnl": pnl, "exit": pnl.index[-1],
                         "exit_gross": exit_gross, "entry_cost": cost * notional})
            equity -= cost * notional
        assert equity > 0, "Non-positive portfolio equity"
        daily.at[d] = equity / prev - 1
        active_slots.at[d] = len(live)
        prev = equity
    assert not live, "Positions still open at the end of the evaluation window"
    return daily, active_slots, np.array(trade_net)


def backtest_summary(daily, active_slots, trade_net, n_slots):
    """Annualised return, volatility, Sharpe (cash earns zero), drawdown and trade statistics."""
    wealth = (1 + daily).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    ann_return = daily.mean() * 252
    vol = daily.std() * np.sqrt(252)
    return {"ann_return": ann_return,
            "cagr": wealth.iloc[-1] ** (252 / len(daily)) - 1,
            "ann_vol": vol,
            "sharpe": ann_return / vol if vol > 0 else np.nan,
            "max_drawdown": (wealth / peak - 1).min(),
            "total_return": wealth.iloc[-1] - 1,
            "n_trades": len(trade_net),
            "hit_rate": (trade_net > 0).mean() if len(trade_net) else np.nan,
            "mean_trade_bp": 1e4 * trade_net.mean() if len(trade_net) else np.nan,
            "active_day_share": (active_slots > 0).mean(),
            "mean_slot_allocation": active_slots.mean() / n_slots}


# =====================================================================================
# Inference (notebook 08)
# =====================================================================================

def block_bootstrap_test(df, stat_fn, freq="Q", n_boot=10000, seed=42, level=0.95):
    """Estimate, percentile CI and two-sided p-value of H0: statistic = 0, from the same block resamples.
    The p-value recentres the draws on the null: p = (1 + #{|draw - estimate| >= |estimate|}) / (B + 1)."""
    assert df["date"].notna().all(), "Missing dates: blocks would differ from groupby"
    codes = df["date"].dt.to_period(freq).to_numpy()
    blocks = [np.flatnonzero(codes == k) for k in sorted(pd.unique(codes))]
    rng = np.random.default_rng(seed)
    estimate = stat_fn(df)
    draws = np.array([stat_fn(df.iloc[np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])])
                      for _ in range(n_boot)], dtype=float)
    draws = draws[np.isfinite(draws)]
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(draws, [tail, 100 - tail])
    p_value = (1 + np.sum(np.abs(draws - estimate) >= abs(estimate))) / (len(draws) + 1)
    return estimate, low, high, p_value


def holm(p_values, alpha=0.05):
    """Holm step-down adjustment. Returns adjusted p-values and rejection decisions (family-wise error <= alpha)."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted, adjusted <= alpha