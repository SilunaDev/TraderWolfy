"""Causal hourly features and an 8-hour-ahead direction label (entry at next open)."""
from __future__ import annotations
import numpy as np, pandas as pd
from astra_lab.baseline import resample
from astra_lab.features import indicators as I

H = 8


def make(df15: pd.DataFrame, funding=None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    d = resample(df15, "1h"); o, h, l, c, v = (d[k].values for k in ("open", "high", "low", "close", "volume")); a = I.atr(h, l, c); lr = np.diff(np.log(c), prepend=np.nan)
    s1, s7 = pd.Series(lr).rolling(24).std().values, pd.Series(lr).rolling(168).std().values; X = {}
    for n in (1, 4, 24, 72): X[f"ret_{n}"] = I.roc(c, n) / (s7 * n ** .5)
    for n in (20, 50, 200): X[f"ema_dist_{n}"] = (c - I.ema(c, n)) / a
    p, m, adx = I.dmi(h, l, c); X |= {"rsi": I.rsi(c), "adx": adx, "di_diff": p - m, "macd": I.macd_hist(c) / a, "natr": a / c * 100, "vol_ratio": s1 / s7, "volp": I.percentrank(a / c, 500)}
    lv = np.log(np.maximum(v, 1e-9)); X["volume_z"] = (lv - I.sma(lv, 168)) / I.stdev(lv, 168); tb = 2 * d.taker_buy_volume.values - v; X["imb_1"] = tb / np.maximum(v, 1e-9); X["imb_12"] = pd.Series(tb).rolling(12).sum().values / np.maximum(pd.Series(v).rolling(12).sum().values, 1e-9)
    for n in (24, 168): hi, lo = I.highest(h, n), I.lowest(l, n); X[f"range_pos_{n}"] = (c - lo) / np.maximum(hi - lo, 1e-9)
    X["vwap_dist"] = (c - I.grouped_vwap((h + l + c) / 3, v, d.index.floor("D").asi8)) / a; hr = d.index.hour.values; X |= {"hour_sin": np.sin(hr * np.pi / 12), "hour_cos": np.cos(hr * np.pi / 12), "weekend": (d.index.day_of_week.values >= 5) * 1.0}
    if funding is not None: ix = np.searchsorted(funding.index.values, d.index.values + np.timedelta64(1, "h"), side="right") - 1; X["funding"] = np.where(ix >= 0, funding.rate.values[np.maximum(ix, 0)], np.nan) * 1e4
    op = pd.Series(o, d.index); fwd = op.shift(-1 - H) / op.shift(-1) - 1; X = pd.DataFrame(X, d.index).replace([np.inf, -np.inf], np.nan); ok = X.notna().all(axis=1) & fwd.notna()
    return X[ok].clip(-50, 500), (fwd[ok] > 0).astype(int), fwd[ok]
