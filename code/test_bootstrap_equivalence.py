"""Checks that the fast block_bootstrap_ci draws exactly the same resamples as the original
groupby/concat version: same quarterly blocks in the same order, same duplicated rows,
same row order and index labels, same NaN handling, same percentiles for a given seed.
Written with the help of AI tools (Claude, ChatGPT), as declared in the report."""
import numpy as np
import pandas as pd
import pytest

from helpers import block_bootstrap_ci


def reference_draws(df, stat_fn, freq, n_boot, seed):
    """Original implementation (before the refactoring), kept as reference."""
    groups = [g for _, g in df.groupby(df["date"].dt.to_period(freq))]
    rng = np.random.default_rng(seed)
    return [stat_fn(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
            for _ in range(n_boot)]


def fast_draws(df, stat_fn, freq, n_boot, seed):
    """Same resampling as the new block_bootstrap_ci, returning every draw."""
    codes = df["date"].dt.to_period(freq).to_numpy()
    blocks = [np.flatnonzero(codes == k) for k in sorted(pd.unique(codes))]
    rng = np.random.default_rng(seed)
    return [stat_fn(df.iloc[np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])])
            for _ in range(n_boot)]


def random_events(seed, shuffle):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 600))
    dates = pd.Timestamp("1991-01-01") + pd.to_timedelta(rng.integers(0, 12000, n), unit="D")
    df = pd.DataFrame({"date": dates, "y": rng.integers(0, 2, n), "x": rng.normal(size=n)})
    df.loc[rng.random(n) < 0.1, "x"] = np.nan
    if shuffle:
        df = df.sample(frac=1, random_state=seed)
    df.index = rng.permutation(n) + 1000
    return df


STATS = [lambda d: d["x"].mean(),                      # skips NaN
         lambda d: d["x"].to_numpy().mean(),            # propagates NaN
         lambda d: d["x"].iloc[0] - d["x"].iloc[-1],    # depends on row order
         lambda d: np.nan if d["y"].nunique() < 2 else d.groupby("y")["x"].mean().diff().iloc[-1]]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("freq", ["Q", "M"])
def test_same_resamples_and_intervals(seed, freq):
    df = random_events(seed, shuffle=seed % 2 == 1)
    for a, b in zip(reference_draws(df, lambda d: d, freq, 20, seed), fast_draws(df, lambda d: d, freq, 20, seed)):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    for fn in STATS:
        ref = np.array(reference_draws(df, fn, freq, 200, seed), dtype=float)
        np.testing.assert_array_equal(ref, np.array(fast_draws(df, fn, freq, 200, seed), dtype=float))
        tail = 100 * (1 - 0.95) / 2                       # same expression as in the function
        np.testing.assert_array_equal(np.nanpercentile(ref, [tail, 100 - tail]),
                                      block_bootstrap_ci(df, fn, freq=freq, n_boot=200, seed=seed))
