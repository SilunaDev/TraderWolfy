"""Objective, causal versions of discretionary 'smart money' / Dow / Fibonacci ideas. Pivots are used only after L confirming bars."""
from __future__ import annotations
import numpy as np
from numba import njit

NAMES = ["bos", "choch", "mss", "order_block_retest", "fvg_retest", "liquidity_sweep", "dow_theory", "sr_bounce", "wyckoff_spring", "fib"]


@njit(cache=True)
def events(o, h, l, c, v, a, L=5, fib=0.618, expiry=100):
    n = c.size; out = np.zeros((10, n), np.int8); nan = np.nan
    P = np.full((2, 2), nan); brk = np.ones(2, np.bool_); pi = np.zeros(2, np.int64); trend = 0; dow = 0
    ob = np.full((2, 2), nan); obi = np.zeros(2, np.int64); fv = np.full((2, 2), nan); fvi = np.zeros(2, np.int64)
    flev = np.full(2, nan); finv = np.full(2, nan); fi = np.zeros(2, np.int64)
    X = (h, l)
    for i in range(max(2 * L, 100), n):
        if np.isnan(a[i - 1]): continue
        A = a[i - 1]; p = i - L
        for k in range(2):                                   # k=0 highs, k=1 lows
            sg = 1 if k == 0 else -1; x = X[k]; ok = True
            for j in range(1, L + 1):
                if not (sg * (x[p] - x[p - j]) > 0 and sg * (x[p] - x[p + j]) >= 0): ok = False; break
            if ok:
                P[k, 1] = P[k, 0]; P[k, 0] = x[p]; brk[k] = False; pi[k] = p
                m = 1 - k                                    # impulse from the last opposite pivot -> fib pullback level
                if not np.isnan(P[m, 0]) and pi[m] < p and abs(x[p] - P[m, 0]) >= 3 * A:
                    flev[k] = x[p] - fib * (x[p] - P[m, 0]); finv[k] = P[m, 0]; fi[k] = i
        if not np.isnan(P).any():
            d = 1 if P[0, 0] > P[0, 1] and P[1, 0] > P[1, 1] else (-1 if P[0, 0] < P[0, 1] and P[1, 0] < P[1, 1] else 0)
            if d != 0 and d != dow: out[6, i] = d; dow = d
        disp = abs(c[i] - o[i]) >= 0.8 * A and h[i] - l[i] >= 1.2 * A
        for k in range(2):
            s = 1 if k == 0 else -1; m = 1 - k               # s: long for a break of highs
            # retests of zones created on earlier bars
            for z, zi, idx in ((ob, obi, 3), (fv, fvi, 4)):
                if not np.isnan(z[k, 0]) and i > zi[k]:
                    if i - zi[k] > expiry or s * (c[i] - (z[k, 0] if s > 0 else z[k, 1])) < 0: z[k, 0] = nan
                    elif (l[i] <= z[k, 1] if s > 0 else h[i] >= z[k, 0]): out[idx, i] = s; z[k, 0] = nan
            if not np.isnan(flev[k]) and i > fi[k]:
                if i - fi[k] > expiry or s * (c[i] - finv[k]) < 0: flev[k] = nan
                elif (l[i] <= flev[k] if s > 0 else h[i] >= flev[k]):
                    if s * (c[i] - flev[k]) > 0: out[9, i] = s
                    flev[k] = nan
            # sweep of the last confirmed opposite-side pivot, closing back inside
            q = P[m, 0]
            if not np.isnan(q) and not brk[m]:
                if (l[i] < q and c[i] > q) if s > 0 else (h[i] > q and c[i] < q):
                    out[5, i] = s
                    if h[i - 99:i + 1].max() - l[i - 99:i + 1].min() < 8 * A and v[i] > 1.5 * v[i - 20:i].mean(): out[8, i] = s
                elif abs((l[i] if s > 0 else h[i]) - q) <= 0.2 * A and s * (c[i] - o[i]) > 0 and i - pi[m] > 2 * L: out[7, i] = s
            if not brk[k] and s * (c[i] - P[k, 0]) > 0:
                brk[k] = True
                if trend == s: out[0, i] = s
                elif trend == -s:
                    out[1, i] = s
                    if disp: out[2, i] = s
                trend = s
                for j in range(i - 1, i - 11, -1):
                    if s * (c[j] - o[j]) < 0: ob[k, 0] = l[j]; ob[k, 1] = h[j]; obi[k] = i; break
        dp = abs(c[i - 1] - o[i - 1]) >= 0.8 * a[i - 2] and h[i - 1] - l[i - 1] >= 1.2 * a[i - 2]
        if dp and l[i] > h[i - 2]: fv[0, 0] = h[i - 2]; fv[0, 1] = l[i]; fvi[0] = i
        if dp and h[i] < l[i - 2]: fv[1, 0] = h[i]; fv[1, 1] = l[i - 2]; fvi[1] = i
    return out
