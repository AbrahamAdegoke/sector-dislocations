"""Tests of the inference helpers of notebook 08 (written with the help of AI tools, Claude and ChatGPT)."""
import numpy as np
import pandas as pd

from helpers import block_bootstrap_ci, block_bootstrap_test, holm


def events(seed=0, n=300):
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 2400, n)), unit="D")
    return pd.DataFrame({"date": dates, "x": rng.normal(size=n)})


def test_holm_known_values():
    adjusted, reject = holm([0.01, 0.04, 0.03, 0.005], alpha=0.05)
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
    assert reject.tolist() == [True, False, False, True]


def test_holm_single_and_capped():
    adjusted, reject = holm([0.7, 0.9])
    np.testing.assert_allclose(adjusted, [1.0, 1.0])
    assert not reject.any()


def test_ci_matches_block_bootstrap_ci():
    df = events()
    stat = lambda d: d["x"].mean()
    tail = 100 * (1 - 0.95) / 2
    _, low, high, _ = block_bootstrap_test(df, stat, n_boot=500, seed=3)
    np.testing.assert_allclose([low, high], block_bootstrap_ci(df, stat, n_boot=500, seed=3))


def test_p_value_null_and_strong_effect():
    df = events()
    assert block_bootstrap_test(df, lambda d: d["x"].mean(), n_boot=2000, seed=1)[3] > 0.05
    df["x"] = df["x"] + 1.0
    est, low, high, p = block_bootstrap_test(df, lambda d: d["x"].mean(), n_boot=2000, seed=1)
    assert p == 1 / 2001 and low > 0


def test_p_value_size_under_null():
    rejections = [block_bootstrap_test(events(seed=s), lambda d: d["x"].mean(), n_boot=400, seed=s)[3] < 0.05
                  for s in range(200)]
    assert 0.01 <= np.mean(rejections) <= 0.12