"""Causal indicators (value at bar i uses bars <= i only). Conventions follow Pine v6 `ta.*`."""
from __future__ import annotations
import numpy as np
from numba import njit


@njit(cache=True)
def _smooth(x, n, alpha):
    """Recursive smoothing seeded with the SMA of the first n valid values."""
    out = np.full(x.size, np.nan)
    cnt, tot, prev = 0, 0.0, np.nan
    for i in range(x.size):
        v = x[i]
        if np.isnan(v):
            continue
        if cnt < n:
            cnt += 1; tot += v
            if cnt == n:
                prev = tot / n; out[i] = prev
        else:
            prev = alpha * v + (1 - alpha) * prev; out[i] = prev
    return out


def ema(x, n): return _smooth(np.asarray(x, float), n, 2.0 / (n + 1))
def rma(x, n): return _smooth(np.asarray(x, float), n, 1.0 / n)


def shift(x, k=1):
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    return out


@njit(cache=True)
def _roll(x, n, kind):  # 0 mean, 1 std(pop), 2 max, 3 min, 4 percentrank vs previous n values
    out = np.full(x.size, np.nan)
    start = n if kind == 4 else n - 1
    for i in range(start, x.size):
        w = x[i - n:i] if kind == 4 else x[i - n + 1:i + 1]
        if np.isnan(w).any() or np.isnan(x[i]):
            continue
        if kind == 0: out[i] = w.mean()
        elif kind == 1: out[i] = w.std()
        elif kind == 2: out[i] = w.max()
        elif kind == 3: out[i] = w.min()
        else: out[i] = 100.0 * (w <= x[i]).sum() / n
    return out


def _f(x): return np.asarray(x, float)
def sma(x, n): return _roll(_f(x), n, 0)
def stdev(x, n): return _roll(_f(x), n, 1)
def highest(x, n): return _roll(_f(x), n, 2)
def lowest(x, n): return _roll(_f(x), n, 3)
def percentrank(x, n): return _roll(_f(x), n, 4)


def true_range(h, l, c):
    pc = shift(c); tr = np.fmax(h - l, np.fmax(np.abs(h - pc), np.abs(l - pc)))
    return tr


def atr(h, l, c, n=14): return rma(true_range(h, l, c), n)


def rsi(c, n=14):
    d = np.diff(c, prepend=np.nan)
    up, dn = rma(np.where(np.isnan(d), np.nan, np.maximum(d, 0)), n), rma(np.where(np.isnan(d), np.nan, np.maximum(-d, 0)), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dn == 0, 100.0, 100 - 100 / (1 + up / dn))


def dmi(h, l, c, n=14):
    """(+DI, -DI, ADX), each on the 0-100 scale."""
    up, dn = h - shift(h), shift(l) - l
    pdm = np.where(np.isnan(up), np.nan, np.where((up > dn) & (up > 0), up, 0.0))
    mdm = np.where(np.isnan(dn), np.nan, np.where((dn > up) & (dn > 0), dn, 0.0))
    tr = true_range(h, l, c); tr[0] = np.nan
    s = rma(tr, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        p, m = 100 * rma(pdm, n) / s, 100 * rma(mdm, n) / s
        dx = np.where(p + m == 0, 0.0, np.abs(p - m) / (p + m))
    return p, m, 100 * rma(dx, n)


def macd_hist(c, a=12, b=26, s=9):
    m = ema(c, a) - ema(c, b); return m - ema(m, s)


def stoch_k(h, l, c, n=14, s=3):
    lo, hi = lowest(l, n), highest(h, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return sma(np.where(hi > lo, 100 * (c - lo) / (hi - lo), 50.0), s)


def roc(c, n): return c / shift(c, n) - 1


@njit(cache=True)
def wma(x, n):
    out = np.full(x.size, np.nan); d = n * (n + 1) / 2
    for i in range(n - 1, x.size):
        t = 0.0
        for k in range(n):
            t += x[i - k] * (n - k)
        out[i] = t / d
    return out


def hma(c, n=55): return wma(2 * wma(c, n // 2) - wma(c, n), int(n ** 0.5))


@njit(cache=True)
def kama(c, n=10, fast=2, slow=30):
    out = np.full(c.size, np.nan); f, s = 2 / (fast + 1), 2 / (slow + 1)
    if c.size <= n: return out
    prev = c[n - 1]
    for i in range(n, c.size):
        vol = np.abs(np.diff(c[i - n:i + 1])).sum()
        er = abs(c[i] - c[i - n]) / vol if vol > 0 else 0.0
        prev = prev + (er * (f - s) + s) ** 2 * (c[i] - prev); out[i] = prev
    return out


@njit(cache=True)
def _supertrend(h, l, c, a, mult):
    d = np.zeros(c.size); ub = lb = np.nan; cur = 1.0
    for i in range(1, c.size):
        if np.isnan(a[i]): continue
        mid = (h[i] + l[i]) / 2; u, b = mid + mult * a[i], mid - mult * a[i]
        ub = u if np.isnan(ub) or u < ub or c[i - 1] > ub else ub
        lb = b if np.isnan(lb) or b > lb or c[i - 1] < lb else lb
        if cur > 0 and c[i] < lb: cur = -1.0
        elif cur < 0 and c[i] > ub: cur = 1.0
        d[i] = cur
    return d


def supertrend_dir(h, l, c, n=10, mult=3.0): return _supertrend(h, l, c, atr(h, l, c, n), mult)


def ichimoku(h, l):
    """Tenkan, Kijun and the cloud ALREADY visible at bar i (spans computed 26 bars earlier). No Chikou: it uses the future."""
    mid = lambda n: (highest(h, n) + lowest(l, n)) / 2
    t, k = mid(9), mid(26)
    return t, k, shift((t + k) / 2, 26), shift(mid(52), 26)


def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3; d = np.diff(tp, prepend=np.nan); f = tp * v
    pos, neg = sma(np.where(d > 0, f, 0.0), n), sma(np.where(d < 0, f, 0.0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(neg == 0, 100.0, 100 - 100 / (1 + pos / neg))


@njit(cache=True)
def grouped_vwap(p, v, g):
    out = np.empty(p.size); a = b = 0.0
    for i in range(p.size):
        if i == 0 or g[i] != g[i - 1]: a = b = 0.0
        a += p[i] * v[i]; b += v[i]; out[i] = a / b if b > 0 else p[i]
    return out


@njit(cache=True)
def poc(tp, v, look=96, bins=24, step=4):
    """Rolling volume-profile point of control, refreshed every `step` bars."""
    out = np.full(tp.size, np.nan); last = np.nan
    for i in range(look - 1, tp.size):
        if (i - look + 1) % step == 0:
            w = tp[i - look + 1:i + 1]; lo, hi = w.min(), w.max()
            if hi > lo:
                acc = np.zeros(bins)
                for k in range(look):
                    acc[min(bins - 1, int((w[k] - lo) / (hi - lo) * bins))] += v[i - look + 1 + k]
                last = lo + (acc.argmax() + 0.5) * (hi - lo) / bins
        out[i] = last
    return out
