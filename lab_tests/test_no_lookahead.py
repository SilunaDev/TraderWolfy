"""Truncation test: a value at bar i must be identical whether or not later bars exist."""
import numpy as np, pandas as pd, pytest
from astra_lab import baseline as B
from astra_lab.ml.dataset import H, make
from astra_lab.signals.library import build

CUTS = (4001, 6203, 8002)


@pytest.fixture(scope="module")
def aux(bars):
    t = pd.date_range(bars.index[0], bars.index[-1], freq="8h"); r = np.random.default_rng(1); u = pd.date_range(bars.index[0], bars.index[-1], freq="5min")
    return pd.DataFrame({"rate": r.normal(1e-4, 3e-4, len(t))}, t), pd.DataFrame({"sum_open_interest": 1e5 * np.exp(np.cumsum(r.normal(0, 2e-3, len(u))))}, u)


@pytest.mark.parametrize("cut", CUTS)
def test_every_methodology_is_causal(bars, aux, cut):
    full, part = build(bars, *aux), build(bars.iloc[:cut], *aux)
    bad = [k for k in full if not np.array_equal(full[k][1][:cut], part[k][1])]
    assert not bad, bad
    assert len(full) > 40


@pytest.mark.parametrize("cut", CUTS)
def test_baseline_is_causal(bars, cut):
    a, b = B.signals(bars), B.signals(bars.iloc[:cut]); pd.testing.assert_frame_equal(a.iloc[:cut], b)


def test_ml_features_are_causal_and_label_is_future(bars, aux):
    X, y, f = make(bars, aux[0]); X2, *_ = make(bars.iloc[:6000], aux[0]); pd.testing.assert_frame_equal(X.loc[X2.index], X2)
    o = B.resample(bars, "1h").open; t = X.index[50]; i = o.index.get_loc(t); assert f[t] == pytest.approx(o.iloc[i + 1 + H] / o.iloc[i + 1] - 1)


def test_htf_uses_only_completed_bars(bars):
    v = pd.Series(B.htf_trend(bars, "1h"), bars.index); h = B.resample(bars, "1h"); t = pd.Series(B._trend(h.close.values, h.high.values, h.low.values), h.index); k = h.index[1500]
    assert (v[k:k + pd.Timedelta("45min")] == t.iloc[1499]).all()


def test_legacy_htf_lookahead_is_documented(bars):
    """Regression proof of the v1 Python bug: at 10:15 it already sees the 10:00-11:00 close."""
    from research.features.htf import HTFContext
    d = bars.iloc[:3000]; k = pd.Timestamp("2024-01-20 10:00", tz="UTC"); leaked = HTFContext(d, "15m", "1H", "4H").get_htf_snapshot(k + pd.Timedelta("15min"))["htf1_close"]
    assert leaked == d.close[k + pd.Timedelta("45min")]
