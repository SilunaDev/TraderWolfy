import numpy as np, pandas as pd
from astra_lab.experiments.multi_market import features


def _hourly(n=9000, seed=3):
    rng = np.random.default_rng(seed); c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n))); o = np.r_[c[0], c[:-1]]; ix = pd.date_range("2015-01-05", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999, "close": c, "volume": 1.0, "taker_buy_volume": 0.5}, index=ix)


def test_votes_and_combined_signals_do_not_use_the_future():
    h = _hourly(); x, V, s = features(h); cut = x.index[1500]; x2, V2, s2 = features(h[h.index < cut])       # cut on a 4h boundary, usually mid-day for the daily trend
    n = len(x2); assert n == 1500
    pd.testing.assert_frame_equal(V.iloc[:n], V2, check_freq=False)
    for k in s: np.testing.assert_array_equal(s[k][:n], s2[k], err_msg=k)
    assert all(np.any(v != 0) for v in s.values())
