"""Functions shared by several notebooks. Every rolling estimate uses past data only.

Written with the help of Claude (Anthropic), from a specification by the author, and reviewed
with ChatGPT (OpenAI). Both tools are declared in the appendix of the paper.
"""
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
    """Concentration of absolute returns over the window: max|x| / sum|x|.

    Between 1/window (gradual drift) and 1 (single-day shock). It measures how concentrated
    the absolute moves are, not the share of the net dislocation due to one day.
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
    groups = [g for _, g in df.groupby(df["date"].dt.to_period(freq))]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        stats.append(stat_fn(pd.concat([groups[i] for i in pick])))
    tail = 100 * (1 - level) / 2
    return np.nanpercentile(stats, [tail, 100 - tail])