"""Exact logical port of pine/astra_indicator.pine v1.0 - signals AND its Live-Stats tracker, bugs included."""
from __future__ import annotations
import numpy as np, pandas as pd
from numba import njit
from astra_lab.features import indicators as I


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    agg |= {k: "sum" for k in ("quote_volume", "trades", "taker_buy_volume") if k in df}
    return df.resample(rule, closed="left", label="left").agg(agg).dropna(subset=["close"])


def _trend(c, h, l):
    a = I.shift(I.atr(h, l, c)); e20, e50, e200 = I.ema(c, 20), I.ema(c, 50), I.ema(c, 200)
    return np.clip(0.4 * np.clip((e20 - e50) / a, -1, 1) + 0.3 * np.clip((e50 - I.shift(e50, 5)) / a, -1, 1) + 0.3 * np.sign(c - e200), -1, 1)


def htf_trend(df: pd.DataFrame, rule: str) -> np.ndarray:
    """request.security(..., f()[1], lookahead_on): during HTF bar k the value is f(k-1), i.e. confirmed only."""
    b = resample(df, rule); t = pd.Series(I.shift(_trend(b.close.values, b.high.values, b.low.values)), index=b.index)
    return t.reindex(df.index.floor(rule)).values


def signals(df: pd.DataFrame, floor=75.0, cooldown=5, stop_mult=2.5, htf=("1h", "4h"), warmup=600, drop: frozenset = frozenset()) -> pd.DataFrame:
    """`drop` disables gates for ablation: vol htf regime rsi adx disp session score. Default = the original indicator."""
    on = lambda g: g in drop
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    A = I.atr(h, l, c); e20, e50, e200 = I.ema(c, 20), I.ema(c, 50), I.ema(c, 200)
    T = _trend(c, h, l); vp = I.percentrank(A / c * 100, 100); r = I.rsi(c); dp, dm, adx = I.dmi(h, l, c)
    h1, h2 = htf_trend(df, htf[0]), htf_trend(df, htf[1])
    disp = (np.abs(c - o) >= 0.8 * A) & (h - l >= 1.2 * A); dprev = np.r_[False, disp[:-1]]
    fvg = {1: (l > I.shift(h, 2)) & dprev, -1: (h < I.shift(l, 2)) & dprev}
    hour = df.index.hour; base = (np.arange(len(df)) >= warmup) & (on("vol") | ~(vp > 95)) & (on("adx") | (adx > 18)) & (on("disp") | disp) & (on("session") | ((hour >= 6) & (hour < 21)))
    fl = np.where(vp < 25, floor + 10, floor); out = {}
    for s in (1, -1):
        x = lambda a, b: s * (a - b) > 0
        S = np.where(x(c, e20) & x(e20, e50) & x(c, e200), 1.0, np.where(x(c, e50) & x(c, e200), 0.5, 0.0))
        Tq = np.where(s * T >= 0.5, 1.0, np.where(s * T >= 0.35, 0.5, 0.0))
        rr = r if s > 0 else 100 - r
        M = np.where((rr > 50) & (rr < 75), np.where(rr > 60, 1.0, 0.5), 0.0)
        V = np.where((adx > 20) & x(dp, dm), 1.0, 0.0); L = np.where(fvg[s], 1.0, 0.5)
        q = 100 * (0.25 * S + 0.30 * Tq + 0.20 * M + 0.15 * V + 0.10 * L)
        out[s] = (q, base & (on("htf") | ((s * h1 >= 0.35) & ~(s * h2 <= -0.35))) & (on("regime") | (s * T >= 0.4)) & (on("rsi") | (rr < 78)) & (on("score") | (q > fl)))
    raw = np.where(out[1][1], 1, np.where(out[-1][1], -1, 0)).astype(np.int8)
    return pd.DataFrame({"sig": _cooldown(raw, cooldown), "raw": raw, "stop_dist": A * stop_mult, "atr": A, "q_bull": out[1][0],
                         "q_bear": out[-1][0], "trend": T, "volp": vp, "rsi": r, "adx": adx, "htf1": h1, "htf2": h2}, index=df.index)


@njit(cache=True)
def _cooldown(raw, k):
    out = np.zeros_like(raw); last = -10**9
    for i in range(raw.size):
        if raw[i] != 0 and i - last > k: out[i] = raw[i]; last = i
    return out


@njit(cache=True)
def _tracker(h, l, c, sig, dist, rr, start):
    rows = []; act = False; e = s = t = 0.0; side = 0; i0 = -1
    for i in range(start, c.size):
        if sig[i] != 0:
            if act: rows.append((i0, i, side, e, s, t, 0))        # overwritten: outcome lost by the indicator
            act = True; side = sig[i]; e = c[i]; s = e - side * dist[i]; t = e + side * dist[i] * rr; i0 = i
        if act:                                                   # NB: runs on the signal bar itself, TP tested first
            sl = l[i] <= s if side > 0 else h[i] >= s
            tp = h[i] >= t if side > 0 else l[i] <= t
            if tp: rows.append((i0, i, side, e, s, t, 2 if sl else 1)); act = False
            elif sl: rows.append((i0, i, side, e, s, t, -2 if i == i0 else -1)); act = False
    if act: rows.append((i0, c.size - 1, side, e, s, t, 9))
    return rows

OUTCOME = {0: "OVERWRITTEN", 1: "WIN", 2: "WIN_AMBIGUOUS", -1: "LOSS", -2: "LOSS_ON_SIGNAL_BAR", 9: "OPEN"}


def pine_live_stats(df: pd.DataFrame, sg: pd.DataFrame, since: str, rr=1.5):
    """Reproduce the dashboard: returns (summary as displayed, per-signal log)."""
    start = int(df.index.searchsorted(pd.Timestamp(since, tz="UTC")))
    rows = _tracker(df.high.values, df.low.values, df.close.values, sg.sig.values, sg.stop_dist.values, rr, start)
    t = pd.DataFrame(rows, columns=["i", "j", "side", "entry", "stop", "tp1", "code"])
    if len(t) == 0: return {"signals": 0}, t
    t["signal_time"], t["end_time"], t["outcome"] = df.index[t.i], df.index[t.j], t.code.map(OUTCOME)
    w, x = int(t.code.isin([1, 2]).sum()), int((t.code < 0).sum())
    return {"signals": len(t), "wins": w, "losses": x, "shown_win_rate": round(100 * w / len(t), 1),
            "resolved_win_rate": round(100 * w / max(1, w + x), 1), "total_R": w * rr - x, "overwritten": int((t.code == 0).sum()), "open": int((t.code == 9).sum())}, t
