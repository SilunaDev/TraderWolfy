import numpy as np, pandas as pd, pytest
from astra_lab.experiments import multi_market as MM
from astra_lab.features import indicators as I
from astra_lab.signals.patterns import build


def _bars(freq, n=40000, seed=5):
    ix = pd.date_range("2015-01-04", periods=n * 2, freq=freq, tz="UTC"); ix = ix[ix.dayofweek < 5][:n]; r = np.random.default_rng(seed); c = 100 * np.exp(np.cumsum(r.normal(0, .001, len(ix)))); o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + r.random(len(ix)) * .001), "low": np.minimum(o, c) * (1 - r.random(len(ix)) * .001), "close": c}, index=ix)


@pytest.mark.parametrize("freq", ["15min", "1h", "4h"])
def test_patterns_fire_both_ways_and_never_change_when_later_bars_arrive(freq):
    d = _bars(freq); full = build(d, freq != "4h")
    for cut in (7003, 19997, 33333):
        part = build(d.iloc[:cut], freq != "4h")
        for k in full: np.testing.assert_array_equal(full[k][:cut], part[k], err_msg=f"{k} {cut}")
    for k, s in full.items(): assert (s == 1).any() and (s == -1).any(), k


def test_tester_finds_a_planted_edge_and_no_edge_in_noise():
    d = _bars("1h"); m = {"name": "XAUUSD", "x": d, "dist": 2.5 * I.atr(d.high.values, d.low.values, d.close.values)}; c = d.close.values; fut = np.r_[c[24:], np.full(24, np.nan)]; r = np.random.default_rng(1); on = r.random(len(c)) < .02
    good = np.where(on & (r.random(len(c)) < .6), np.sign(np.nan_to_num(fut - c)), np.where(on, r.choice([-1, 1], len(c)), 0)).astype(np.int8); noise = np.where(on, r.choice([-1, 1], len(c)), 0).astype(np.int8)
    a, b = (MM.trades(m, s, d.index[0], d.index[-1]) for s in (good, noise)); assert a.net_r.mean() > .2 and b.net_r.mean() < .05
