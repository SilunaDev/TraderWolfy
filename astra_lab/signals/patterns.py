"""Mechanical versions of candlestick, divergence, harmonic, simplified Elliott, Gann HiLo and session methods.
Every signal is known at the close of its bar; swing points count only once confirmed L bars later."""
from __future__ import annotations
import numpy as np, pandas as pd
from numba import njit
from astra_lab.features import indicators as I, structure as S

NAMES = ("rsi_divergence", "macd_divergence", "rsi_hidden_divergence", "harmonic_xabcd", "abcd", "elliott_wave2_end", "elliott_wave3_break", "elliott_wave4_end", "elliott_wave5_reversal")


@njit(cache=True)
def _swings(h, l, c, rsi, mac, L, expiry):
    n = len(c); out = np.zeros((9, n), np.int8); P = np.zeros(6); X = np.zeros(6, np.int64); T = np.zeros(6, np.int8); k = 0; lvl = 0.0; side = 0; till = -1
    for i in range(2 * L, n):
        if side != 0 and i <= till and (c[i] - lvl) * side > 0: out[6, i] = side; side = 0
        j = i - L; t = 0
        if h[j] >= h[j - L:i + 1].max(): t = 1
        elif l[j] <= l[j - L:i + 1].min(): t = -1
        if t == 0: continue
        p = h[j] if t == 1 else l[j]
        if k and T[5] == t:
            if (p - P[5]) * t <= 0: continue
            P[5], X[5] = p, j                                   # a more extreme swing of the same kind replaces the last one
        else:
            P[:5] = P[1:].copy(); X[:5] = X[1:].copy(); T[:5] = T[1:].copy(); P[5], X[5], T[5] = p, j, t; k = min(6, k + 1)
        s = -t                                                  # a confirmed low suggests a buy
        if k >= 3:
            a, b = X[3], X[5]; d = (P[5] - P[3]) * s; r = (rsi[b] - rsi[a]) * s; m = (mac[b] - mac[a]) * s
            if d < 0 and r > 0: out[0, i] = s
            if d < 0 and m > 0: out[1, i] = s
            if d > 0 and r < 0: out[2, i] = s
            w1 = (P[4] - P[3]) * s; w2 = (P[4] - P[5]) * s
            if w1 > 0 and 0.382 <= w2 / w1 <= 0.786: out[5, i] = s; lvl, side, till = P[4], s, i + expiry
        if k >= 4:
            ab, bc, cd = abs(P[3] - P[2]), abs(P[4] - P[3]), abs(P[5] - P[4])
            if ab > 0 and 0.568 <= bc / ab <= 0.836 and 0.9 <= cd / ab <= 1.1: out[4, i] = s
        if k >= 5:
            xa = abs(P[2] - P[1]); ab, bc = abs(P[3] - P[2]), abs(P[4] - P[3])
            if xa > 0 and ab > 0 and (P[2] - P[1]) * s > 0:
                B, C, D = ab / xa, bc / ab, (P[2] - P[5]) * s / xa
                if 0.332 <= C <= 0.936 and ((abs(B - .618) <= .05 and abs(D - .786) <= .05) or (.352 <= B <= .53 and abs(D - .886) <= .05) or (abs(B - .786) <= .05 and 1.22 <= D <= 1.668) or (.332 <= B <= .668 and abs(D - 1.618) <= .08)): out[3, i] = s
            w1, w3 = (P[2] - P[1]) * s, (P[4] - P[3]) * s        # low, high, low, high, low: end of wave 4
            if w1 > 0 and (P[3] - P[1]) * s > 0 and (P[4] - P[2]) * s > 0 and w3 > w1 and (P[5] - P[2]) * s > 0: out[7, i] = s
        if k >= 6:
            u = -s; w1, w3, w5 = (P[1] - P[0]) * u, (P[3] - P[2]) * u, (P[5] - P[4]) * u      # a finished five-wave move: trade against it
            if w1 > 0 and (P[2] - P[0]) * u > 0 and (P[3] - P[1]) * u > 0 and (P[4] - P[1]) * u > 0 and (P[5] - P[3]) * u > 0 and not (w3 < w1 and w3 < w5): out[8, i] = s
    return out


def candles(o, h, l, c, a) -> dict:
    p = lambda x, k=1: np.r_[np.full(k, np.nan), x[:-k]]; body, rng = np.abs(c - o), h - l; lo, hi = l <= I.lowest(l, 10), h >= I.highest(h, 10); lo1, hi1 = lo | (p(lo.astype(float)) == 1), hi | (p(hi.astype(float)) == 1)
    f = lambda up, dn: np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8); up, dn = c > o, c < o; o1, c1, h1, l1, o2, c2 = p(o), p(c), p(h), p(l), p(o, 2), p(c, 2)
    uw, lw = h - np.maximum(o, c), np.minimum(o, c) - l; inside = (h1 <= p(h, 2)) & (l1 >= p(l, 2)); small = np.abs(c1 - o1) < 0.3 * np.abs(c2 - o2); big = np.abs(c2 - o2) > 0.5 * a
    return {"engulfing": f(up & (c1 < o1) & (c >= o1) & (o <= c1) & (body > np.abs(c1 - o1)) & lo1, dn & (c1 > o1) & (c <= o1) & (o >= c1) & (body > np.abs(c1 - o1)) & hi1),
            "pin_bar": f((lw > 2 * body) & (lw > .6 * rng) & lo & (rng > .5 * a), (uw > 2 * body) & (uw > .6 * rng) & hi & (rng > .5 * a)), "star": f((c2 < o2) & big & small & up & (c > (o2 + c2) / 2), (c2 > o2) & big & small & dn & (c < (o2 + c2) / 2)),
            "inside_bar_break": f(inside & (c > p(h, 2)), inside & (c < p(l, 2))), "three_soldiers": f(up & (c1 > o1) & (c2 > o2) & (c > c1) & (c1 > c2) & (c - o2 > 1.5 * a), dn & (c1 < o1) & (c2 < o2) & (c < c1) & (c1 < c2) & (o2 - c > 1.5 * a))}


@njit(cache=True)
def _range(day, build, trade, h, l, c, fade):
    out = np.zeros(len(c), np.int8); cur = -1; hi = lo = 0.0; ok = False; done = True
    for i in range(len(c)):
        if day[i] != cur: cur = day[i]; ok = done = False
        if build[i]: hi, lo = (max(hi, h[i]), min(lo, l[i])) if ok else (h[i], l[i]); ok = True
        elif trade[i] and ok and not done:
            if fade: s = -1 if h[i] > hi and c[i] < hi else 1 if l[i] < lo and c[i] > lo else 0
            else: s = 1 if c[i] > hi else -1 if c[i] < lo else 0
            if s: out[i] = s; done = True                        # first signal of the day only
    return out


def sessions(d: pd.DataFrame, ev: np.ndarray) -> dict:
    h, l, c, o = d.high.values, d.low.values, d.close.values, d.open.values; L, N = d.index.tz_convert("Europe/London"), d.index.tz_convert("America/New_York"); day = lambda z: (z.year * 10000 + z.month * 100 + z.day).values.astype(np.int64); lh, nh = L.hour.values, N.hour.values
    asia, lon = lh < 7, (lh >= 7) & (lh < 11); kz = ((lh >= 7) & (lh < 10)) | ((nh >= 8) & (nh < 11));
    nfp = np.zeros(len(d), np.int8); tf = d.index.to_series().diff().median(); m = N.hour.values * 60 + N.minute.values; ff = (N.dayofweek.values == 4) & (N.day.values <= 7); start = 510 if tf < pd.Timedelta("1h") else 480; end = np.flatnonzero(ff & (m == (555 if start == 510 else 540)))      # last bar of the first hour after 8:30 New York
    pos = {t: i for i, t in enumerate(zip(day(N), m))}
    for e in end: s = pos.get((int(N.year[e] * 10000 + N.month[e] * 100 + N.day[e]), start)); nfp[e] = 0 if s is None else int(np.sign(c[e] - o[s]))
    return {"asian_breakout": _range(day(L), asia, lon, h, l, c, False), "asian_sweep": _range(day(L), asia, lon, h, l, c, True), "ny_range_break": _range(day(N), nh == 8, (nh >= 9) & (nh < 12), h, l, c, False),
            "fvg_killzone": np.where(kz, ev[S.NAMES.index("fvg_retest")], 0).astype(np.int8), "sweep_killzone": np.where(kz, ev[S.NAMES.index("liquidity_sweep")], 0).astype(np.int8), "nfp_momentum": nfp}


def build(d: pd.DataFrame, intraday: bool, L: int = 5) -> dict:
    o, h, l, c = (d[k].values.astype(float) for k in ("open", "high", "low", "close")); a = I.atr(h, l, c); s = pd.Series(c); mac = (s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()).values; x = s.diff(); g = x.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); b = (-x).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); rsi = (100 * g / (g + b)).fillna(50).values
    out = candles(o, h, l, c, a); W = _swings(h, l, c, rsi, mac, L, 100); out |= {k: W[i] for i, k in enumerate(NAMES)}
    H, Lo = pd.Series(h).rolling(10).mean().shift(1).values, pd.Series(l).rolling(10).mean().shift(1).values; st = pd.Series(np.where(c > H, 1.0, np.where(c < Lo, -1.0, np.nan))).ffill().fillna(0).values; out["gann_hilo"] = np.where((st != np.r_[0, st[:-1]]) & (np.r_[0, st[:-1]] != 0), st, 0).astype(np.int8)
    if intraday: out |= sessions(d, S.events(o, h, l, c, np.ones(len(c)), a))
    return out
