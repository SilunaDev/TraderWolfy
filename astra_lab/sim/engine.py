"""One simulator for backtests AND paper trading. Conservative by construction:
signal at close of i -> fill at open of i+1; stop beats target inside one bar; gaps through the stop fill at the open;
targets never get price improvement; fees + spread + slippage on both sides; perpetual funding when supplied."""
from __future__ import annotations
import numpy as np, pandas as pd
from numba import njit

REASONS = {1: "TARGET", -1: "STOP", 2: "TIME", 3: "SIGNAL", 9: "END_OF_DATA"}


@njit(cache=True)
def _run(o, h, l, c, sig, dist, tp_r, max_hold, cost, cumf, exit_sig):
    n = c.size; out = []; i = 0
    while i < n - 1:
        if sig[i] == 0 or not (dist[i] > 0):
            i += 1; continue
        s = sig[i]; e = i + 1; px = o[e]; d = dist[i]; stop = px - s * d; tgt = px + s * d * tp_r
        ex = np.nan; why = 9; j = e; mae = 0.0; mfe = 0.0; amb = 0
        while j < n:
            if j > e and (s > 0 and o[j] <= stop or s < 0 and o[j] >= stop): ex = o[j]; why = -1; break
            adv = (px - l[j]) if s > 0 else (h[j] - px); fav = (h[j] - px) if s > 0 else (px - l[j])
            mae = max(mae, adv / d); mfe = max(mfe, fav / d)
            hs = l[j] <= stop if s > 0 else h[j] >= stop
            ht = (h[j] >= tgt if s > 0 else l[j] <= tgt) if tp_r > 0 else False
            if hs: ex = stop; why = -1; amb = 1 if ht else 0; break
            if ht: ex = tgt; why = 1; break
            if j - e + 1 >= max_hold: ex = c[j]; why = 2; break
            if exit_sig[j] == -s and j + 1 < n: j += 1; ex = o[j]; why = 3; break
            j += 1
        if j >= n: j = n - 1; ex = c[j]
        gross = s * (ex - px) / d; cst = cost * (px + ex) / d; fund = s * (cumf[j] - cumf[e]) * px / d
        out.append((i, e, j, s, px, stop, tgt, ex, why, amb, d / px, gross, cst, fund, gross - cst - fund, mae, mfe))
        i = j if j > i else i + 1
    return out

COLS = ["i", "entry_i", "exit_i", "side", "entry", "stop", "target", "exit", "why", "ambiguous", "risk_pct", "gross_r", "cost_r", "funding_r", "net_r", "mae_r", "mfe_r"]


def simulate(df: pd.DataFrame, sig, stop_dist, tp_r=1.5, max_hold=96, cost=0.0, funding: pd.DataFrame | None = None, exit_sig=None) -> pd.DataFrame:
    """One position at a time. tp_r<=0 disables the target. exit_sig=-side closes at the next open."""
    o, h, l, c = (df[k].values.astype(float) for k in ("open", "high", "low", "close"))
    cumf = np.zeros(len(df))
    if funding is not None and len(funding):
        f = funding["rate"].cumsum(); k = np.searchsorted(f.index.values, df.index.values, side="right")
        cumf = np.r_[0.0, f.values][k]
    es = np.zeros(len(df), np.int8) if exit_sig is None else np.asarray(exit_sig, np.int8)
    rows = _run(o, h, l, c, np.asarray(sig, np.int8), np.asarray(stop_dist, float), float(tp_r), int(max_hold), float(cost), cumf, es)
    t = pd.DataFrame(rows, columns=COLS)
    t["signal_time"], t["entry_time"], t["exit_time"] = (df.index[t[k].astype(int)] for k in ("i", "entry_i", "exit_i"))
    t["reason"] = t.why.map(REASONS)
    return t


def equity(trades: pd.DataFrame, index: pd.DatetimeIndex, risk=0.005, max_lev=3.0) -> pd.Series:
    """Daily equity (start 1.0), fixed-fractional risk with a leverage cap; P&L booked on the exit day."""
    days = pd.date_range(index[0].floor("D"), index[-1].floor("D"), freq="D")
    if len(trades) == 0: return pd.Series(1.0, days)
    frac = np.minimum(risk, max_lev * trades.risk_pct.values)
    g = pd.Series(np.log(np.maximum(1 + frac * trades.net_r.values, 1e-9)), pd.DatetimeIndex(trades.exit_time).floor("D"))
    return np.exp(g.groupby(level=0).sum().reindex(days, fill_value=0).cumsum())
