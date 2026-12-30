"""One function per methodology -> {-1,0,+1} entry events at bar close. Textbook parameters, deliberately NOT tuned."""
from __future__ import annotations
import numpy as np, pandas as pd
from astra_lab.features import indicators as I, structure as S


def _flip(state):
    """Event when a +/-1 state changes sign."""
    s = np.nan_to_num(np.sign(state)).astype(np.int8); p = np.r_[s[0], s[:-1]]
    return np.where((s != 0) & (s != p) & (p != 0), s, 0).astype(np.int8)


def _cross(x, lo, hi):
    """+1 when x climbs back above lo, -1 when it falls back below hi."""
    p = I.shift(x)
    return np.where((p < lo) & (x >= lo), 1, np.where((p > hi) & (x <= hi), -1, 0)).astype(np.int8)


def _break(c, up, dn):
    pc, pu, pd_ = I.shift(c), I.shift(up), I.shift(dn)
    return np.where((c > up) & (pc <= pu), 1, np.where((c < dn) & (pc >= pd_), -1, 0)).astype(np.int8)


def build(df: pd.DataFrame, funding: pd.DataFrame | None = None, oi: pd.DataFrame | None = None) -> dict[str, tuple[str, np.ndarray]]:
    o, h, l, c, v = (df[k].values.astype(float) for k in ("open", "high", "low", "close", "volume")); tb = df.taker_buy_volume.values.astype(float)
    a = I.atr(h, l, c); e = lambda n: I.ema(c, n); out = {}
    def add(fam, name, x): out[name] = (fam, np.asarray(x, np.int8))
    # trend / momentum
    add("trend", "ema_20_50", _flip(e(20) - e(50))); add("trend", "sma_50_200", _flip(I.sma(c, 50) - I.sma(c, 200)))
    add("trend", "macd", _flip(I.macd_hist(c))); add("trend", "supertrend", _flip(I.supertrend_dir(h, l, c)))
    hm = I.hma(c); add("trend", "hma_slope", _flip(hm - I.shift(hm))); k = I.kama(c); add("trend", "kama_cross", _flip(c - k))
    for n in (20, 55): add("trend", f"donchian_{n}", _break(c, I.shift(I.highest(h, n)), I.shift(I.lowest(l, n))))
    t, kj, sa, sb = I.ichimoku(h, l); b = _break(c, np.fmax(sa, sb), np.fmin(sa, sb)); add("trend", "ichimoku", np.where(b * (t - kj) > 0, b, 0))
    p, m, adx = I.dmi(h, l, c); x = _flip(p - m); add("trend", "adx_dmi", np.where(adx > 20, x, 0)); add("trend", "roc_24", _flip(I.roc(c, 24)))
    # oscillators / volatility
    add("oscillator", "rsi_30_70", _cross(I.rsi(c), 30, 70)); add("oscillator", "stochastic", _cross(I.stoch_k(h, l, c), 20, 80))
    mid, sd = I.sma(c, 20), I.stdev(c, 20); bu, bl = mid + 2 * sd, mid - 2 * sd; bb = _break(c, bu, bl)
    add("volatility", "bollinger_breakout", bb); add("volatility", "bollinger_reversion", _cross((c - bl) / np.where(sd > 0, bu - bl, np.nan), 0, 1))
    ku, kl = e(20) + 1.5 * a, e(20) - 1.5 * a; add("volatility", "keltner_breakout", _break(c, ku, kl))
    sq = (bu < ku) & (bl > kl); rec = pd.Series(sq).rolling(10).max().shift(1).fillna(0).values > 0; add("volatility", "squeeze_breakout", np.where(rec, bb, 0))
    # volume
    tp = (h + l + c) / 3; day = df.index.floor("D").asi8; wk = (df.index - pd.to_timedelta(df.index.day_of_week, unit="D")).floor("D").asi8
    add("volume", "vwap_session_cross", _flip(c - I.grouped_vwap(tp, v, day))); add("volume", "vwap_weekly_anchor", _flip(c - I.grouped_vwap(tp, v, wk)))
    q = I.poc(tp, v); add("volume", "volume_profile_poc", _flip(c - q))
    obv = np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v); add("volume", "obv_breakout", _break(obv, I.shift(I.highest(obv, 55)), I.shift(I.lowest(obv, 55))))
    add("volume", "mfi_20_80", _cross(I.mfi(h, l, c, v), 20, 80))
    cvd = np.cumsum(2 * tb - v); nl, nh = l <= I.lowest(l, 20), h >= I.highest(h, 20)
    dv = np.where(nl & (cvd > I.lowest(cvd, 20)) & (c > o), 1, np.where(nh & (cvd < I.highest(cvd, 20)) & (c < o), -1, 0)); add("orderflow", "cvd_divergence", dv)
    imb = pd.Series(2 * tb - v).rolling(12).sum().values / np.maximum(pd.Series(v).rolling(12).sum().values, 1e-12); z = (imb - I.sma(imb, 200)) / I.stdev(imb, 200)
    add("orderflow", "taker_imbalance_z2", _break(z, np.full(len(c), 2.0), np.full(len(c), -2.0)))
    # structure
    ev = S.events(o, h, l, c, v, a)
    fam = dict(bos="smc", choch="smc", mss="smc", order_block_retest="smc", fvg_retest="smc", liquidity_sweep="smc", dow_theory="structure", sr_bounce="structure", wyckoff_spring="structure", fib="fibonacci")
    for i, nme in enumerate(S.NAMES): add(fam[nme], "fib_618" if nme == "fib" else nme, ev[i])
    for r in (0.382, 0.5, 0.786): add("fibonacci", f"fib_{int(r*1000)}", S.events(o, h, l, c, v, a, 5, r)[9])
    for r in (0.44, 0.56, 0.70): add("placebo", f"placebo_ratio_{int(r*100)}", S.events(o, h, l, c, v, a, 5, r)[9])
    # derivatives positioning (perpetuals only). The bar's close time is used so nothing published later leaks in.
    step = np.median(np.diff(df.index.values)).astype("timedelta64[ns]"); close_t = df.index.values + step
    if funding is not None:
        f = funding.rate.rolling(3).mean(); ix = np.searchsorted(f.index.values, close_t, side="right") - 1; fr = np.where(ix >= 0, f.values[np.maximum(ix, 0)], np.nan)
        add("derivatives", "funding_extreme_fade", _break(-fr, np.full(len(c), 0.0001), np.full(len(c), -0.0005)))
    if oi is not None:
        # archive rows are 5-minute snapshots: allow a 5 minute publication delay
        ix = np.searchsorted(oi.index.values + np.timedelta64(5, "m"), close_t, side="right") - 1; q = np.where(ix >= 0, oi.sum_open_interest.values[np.maximum(ix, 0)], np.nan); q = np.where(q > 0, q, np.nan)  # zero OI = bad archive rows
        n = max(2, int(np.timedelta64(24, "h") / step)); g, r = I.roc(q, n), I.roc(c, n); add("derivatives", "oi_surge_trend", _flip(np.where((g > 0.05) & (np.abs(r) > 0.01), np.sign(r), -0.0001 * np.sign(r))) * (g > 0.05))
    return out
