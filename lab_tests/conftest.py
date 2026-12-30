import numpy as np, pandas as pd, pytest


@pytest.fixture(scope="session")
def bars():
    """Synthetic 15m OHLCV: tests need no downloaded data."""
    r = np.random.default_rng(7); n = 9000; vol = 0.002 * np.exp(0.5 * np.sin(np.arange(n) / 300)); c = 100 * np.exp(np.cumsum(r.normal(0, vol))); o = np.r_[100, c[:-1]] * (1 + r.normal(0, 1e-4, n))
    w = np.abs(r.normal(0, vol, (2, n))); v = r.lognormal(3, 0.6, n); ix = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC", name="ts")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + w[0]), "low": np.minimum(o, c) * (1 - w[1]), "close": c, "volume": v, "taker_buy_volume": v * r.uniform(0.3, 0.7, n)}, ix)


def frame(rows, start="2024-01-01"):
    d = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float, index=pd.date_range(start, periods=len(rows), freq="15min", tz="UTC")); d["volume"] = 1.0
    return d
