"""Performance statistics with uncertainty."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats
from astra_lab.config import SEED


def wilson(w: int, n: int, a=0.05):
    if n == 0: return (np.nan, np.nan)
    z = stats.norm.ppf(1 - a / 2); p = w / n; d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d; e = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(m - e), float(m + e))


def block_bootstrap_mean(x, reps=2000, block=None, seed=SEED):
    """Circular moving-block bootstrap of the mean; keeps short-range dependence between trades."""
    x = np.asarray(x, float); n = x.size
    if n < 5: return np.full(reps, np.nan)
    b = block or max(1, int(round(n ** (1 / 3)))); rng = np.random.default_rng(seed); k = int(np.ceil(n / b))
    cs = np.r_[0.0, np.cumsum(np.r_[x, x[:b]])]; s = rng.integers(0, n, (reps, k))
    return (cs[s + b] - cs[s]).sum(1) / (k * b)


def drawdown(eq: pd.Series) -> pd.Series: return eq / np.maximum(eq.cummax(), 1.0) - 1


def daily_stats(eq: pd.Series, ppy=365) -> dict:
    r = eq.pct_change().fillna(eq.iloc[0] - 1); sd = r.std(); dn = np.sqrt((np.minimum(r, 0) ** 2).mean())
    yrs = max(len(eq) / ppy, 1e-9); cagr = eq.iloc[-1] ** (1 / yrs) - 1; mdd = float(drawdown(eq).min())
    return {"total_return": float(eq.iloc[-1] - 1), "cagr": float(cagr), "max_drawdown": mdd,
            "sharpe": float(r.mean() / sd * ppy ** .5) if sd > 0 else None, "sortino": float(r.mean() / dn * ppy ** .5) if dn > 0 else None,
            "calmar": float(cagr / -mdd) if mdd < 0 else None}


def summarize(t: pd.DataFrame, eq: pd.Series | None = None, reps=2000) -> dict:
    n = len(t)
    if n == 0: return {"trades": 0, "verdict": "NO_TRADES"}
    r = t.net_r.values; w, x = r[r > 0], r[r <= 0]; bs = block_bootstrap_mean(r, reps)
    lo, hi = (float(v) for v in np.nanpercentile(bs, [2.5, 97.5])) if n >= 5 else (np.nan, np.nan)
    streak = m = 0
    for v in r: streak = streak + 1 if v <= 0 else 0; m = max(m, streak)
    out = {"trades": n, "wins": len(w), "losses": len(x), "win_rate": len(w) / n, "win_rate_ci": wilson(len(w), n),
           "avg_win_r": float(w.mean()) if len(w) else 0.0, "avg_loss_r": float(x.mean()) if len(x) else 0.0,
           "profit_factor": float(w.sum() / -x.sum()) if x.sum() < 0 else None, "gross_expectancy_r": float(t.gross_r.mean()),
           "expectancy_r": float(r.mean()), "expectancy_ci": (lo, hi), "p_value_gt0": float((bs <= 0).mean()) if n >= 5 else None,
           "cost_r_mean": float(t.cost_r.mean()), "funding_r_mean": float(t.funding_r.mean()), "max_consecutive_losses": m,
           "ambiguous_bars": int(t.ambiguous.sum()), "tstat": float(r.mean() / (r.std(ddof=1) / n ** .5)) if n > 2 and r.std() > 0 else None}
    if eq is not None: out |= daily_stats(eq)
    out["verdict"] = "INSUFFICIENT_SAMPLE" if n < 30 else "POSITIVE" if lo > 0 else "NEGATIVE" if hi < 0 else "INCONCLUSIVE"
    return out


def deflated_sharpe(r, n_trials: int, var_trials: float) -> float:
    """Bailey & Lopez de Prado (2014): P(true SR > SR expected from the best of n_trials skill-less trials). Per-observation SR."""
    r = np.asarray(r, float); sr = r.mean() / r.std(ddof=1); g = 0.5772156649
    z = stats.norm.ppf; sr0 = np.sqrt(var_trials) * ((1 - g) * z(1 - 1 / n_trials) + g * z(1 - 1 / (n_trials * np.e)))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(r.size - 1) / np.sqrt(max(1e-12, 1 - stats.skew(r) * sr + (stats.kurtosis(r, fisher=False) - 1) / 4 * sr * sr))))


def bh_fdr(p, q=0.10):
    """Benjamini-Hochberg: boolean mask of discoveries."""
    p = np.asarray(p, float); o = np.argsort(p); ok = p[o] <= q * np.arange(1, p.size + 1) / p.size
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0; m = np.zeros(p.size, bool); m[o[:k]] = True
    return m


def monte_carlo_drawdown(r, risk=0.005, reps=2000, block=5, seed=SEED) -> dict:
    """Block-resampled trade order: distribution of terminal return and max drawdown."""
    r = np.asarray(r, float); n = r.size; rng = np.random.default_rng(seed); k = int(np.ceil(n / block))
    ix = ((rng.integers(0, n, (reps, k))[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    e = np.cumprod(1 + risk * r[ix], 1); dd = (e / np.maximum(np.maximum.accumulate(e, 1), 1) - 1).min(1)
    return {"terminal_p5_p50_p95": [float(v) for v in np.percentile(e[:, -1] - 1, [5, 50, 95])],
            "max_dd_p5_p50_p95": [float(v) for v in np.percentile(dd, [5, 50, 95])], "prob_loss": float((e[:, -1] < 1).mean())}
