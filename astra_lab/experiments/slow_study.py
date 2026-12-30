"""Volatility forecasting, HMM regimes, Fibonacci time zones and daily low-turnover trend rules (dev + val only)."""
from __future__ import annotations
import sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from astra_lab.baseline import resample
from astra_lab.data import store
from astra_lab.experiments import ledger
from astra_lab.features import indicators as I
from astra_lab.stats.metrics import block_bootstrap_mean, daily_stats

warnings.filterwarnings("ignore")


def daily(df): return resample(df, "1D")


def weights(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Target exposure decided at the daily close. Textbook lookbacks, not tuned."""
    c, h, l = d.close.values, d.high.values, d.low.values; r = np.diff(np.log(c), prepend=np.nan)
    vol = pd.Series(r).ewm(span=30, min_periods=30).std().values * 365 ** .5; vt = np.clip(0.20 / vol, 0, 1.5); sg = lambda n: np.sign(I.roc(c, n))
    def don(n, m):
        up, dn, st, s = I.shift(I.highest(h, n)), I.shift(I.lowest(l, m)), np.zeros(len(c)), 0
        for i in range(len(c)): s = 1 if c[i] > up[i] else 0 if c[i] < dn[i] else s; st[i] = s
        return st
    ens = np.nanmean([sg(28), sg(90), sg(180)], 0)
    w = {"buy_hold": np.ones(len(c)), "buy_hold_voltarget": vt, "tsmom_28_ls": sg(28) * vt, "tsmom_90_ls": sg(90) * vt, "tsmom_ensemble_ls": ens * vt, "tsmom_ensemble_long": np.maximum(ens, 0) * vt,
         "sma200_long": (c > I.sma(c, 200)) * vt, "ema_20_100_long": (I.ema(c, 20) > I.ema(c, 100)) * vt, "donchian_55_20_long": don(55, 20) * vt}
    return {k: np.nan_to_num(v) for k, v in w.items()}


def pnl(d: pd.DataFrame, w: np.ndarray, cost: float, funding=None) -> pd.Series:
    """Weight set at close t earns close t -> t+1. Costs on turnover; longs pay funding."""
    r = d.close.pct_change().fillna(0).values; p = np.r_[0, w[:-1]]; turn = np.abs(p - np.r_[0, p[:-1]])
    f = funding.rate.resample("1D").sum().reindex(d.index).fillna(0).values if funding is not None else 0.0
    return pd.Series(p * r - turn * cost - p * f, d.index)


def stat(r: pd.Series, seed=1) -> dict:
    b = block_bootstrap_mean(r.values, 2000, 20, seed); sd = r.std() / 365 ** .5
    return daily_stats((1 + r).cumprod()) | {"sharpe_ci": [float(v) / sd for v in np.percentile(b, [2.5, 97.5])] if sd > 0 else None, "p_value_gt0": float((b <= 0).mean()), "days": len(r)}


def trend(mk):
    d = daily(store.load(mk, "val")); f = store.funding(mk); out = {}
    for k, w in weights(d).items():
        r = pnl(d, w, store.cost(mk), f); a = r[(r.index < store.DEV_END) & (np.arange(len(r)) >= 200)]; v = r[r.index >= store.DEV_END]; out[k] = {"dev": stat(a), "val": stat(v), "turnover_per_year": float(np.abs(np.diff(w)).sum() / len(w) * 365)}
        for s in ("dev", "val"): ledger.record("daily_trend", s, {"market": mk, "rule": k}, out[k][s])
    return out


def volatility(mk):
    from arch import arch_model
    x = store.load(mk, "val"); rv = (np.log(x.close).diff() ** 2).resample("1D").sum() * 1e4; d = daily(x); r = (np.log(d.close).diff() * 100).dropna(); rv = rv.reindex(r.index).clip(lower=1e-3)
    H = pd.DataFrame({"d": np.log(rv), "w": np.log(rv.rolling(7).mean()), "m": np.log(rv.rolling(30).mean())}).shift(1); y = np.log(rv); test = r.index[r.index >= pd.Timestamp("2022-01-01", tz="UTC")]
    P = pd.DataFrame(index=test, columns=["har", "garch"], dtype=float); P["naive_yesterday"] = rv.shift(1).reindex(test); P["ewma_094"] = (r ** 2).ewm(alpha=0.06).mean().shift(1).reindex(test); P["constant"] = rv.expanding().mean().shift(1).reindex(test)
    for m in sorted(set(test.tz_localize(None).to_period("M"))):
        k = test[test.tz_localize(None).to_period("M") == m]; past = r.index < k[0]; A = H[past].dropna(); X = np.c_[np.ones(len(A)), A.values]; b, *_ = np.linalg.lstsq(X, y[A.index].values, rcond=None); s2 = np.var(y[A.index].values - X @ b)
        P.loc[k, "har"] = np.exp(np.c_[np.ones(len(k)), H.loc[k].values] @ b + s2 / 2); g = arch_model(r[past], vol="GARCH", p=1, q=1, dist="t").fit(disp="off").params; q = g["omega"] / max(1e-6, 1 - g["alpha[1]"] - g["beta[1]"]); s = q; e = (r - g["mu"]).values
        for i in range(len(r.index[r.index <= k[-1]])):
            if r.index[i] in P.index and r.index[i] >= k[0]: P.at[r.index[i], "garch"] = s
            s = g["omega"] + g["alpha[1]"] * e[i] ** 2 + g["beta[1]"] * s
    a = rv.reindex(test); res = {c: {"qlike": float((a / P[c] - np.log(a / P[c]) - 1).mean()), "corr_log": float(np.corrcoef(np.log(P[c]), np.log(a))[0, 1])} for c in P}
    ac = lambda z, k: float(pd.Series(z).autocorr(k)); res["_autocorr"] = {"returns_lag1": ac(r, 1), "abs_returns_lag1": ac(r.abs(), 1), "abs_returns_lag10": ac(r.abs(), 10), "bar_95pct": 1.96 / len(r) ** .5}
    return res


def hmm(mk):
    from hmmlearn.hmm import GaussianHMM
    d = daily(store.load(mk, "val")); r = np.log(d.close).diff().dropna() * 100; X = np.c_[r, r.abs().rolling(5, min_periods=1).mean()]; tr = r.index < pd.Timestamp("2023-01-01", tz="UTC"); m = GaussianHMM(2, "full", n_iter=200, random_state=0).fit(X[tr])
    B = m._compute_log_likelihood(X); a = np.log(m.startprob_ + 1e-12) + B[0]; F = [a]
    for t in range(1, len(X)): a = np.logaddexp.reduce(F[-1][:, None] + np.log(m.transmat_ + 1e-12), 0) + B[t]; F.append(a - np.logaddexp.reduce(a))
    hi = int(np.argmax([m.covars_[k][0, 0] for k in range(2)])); st = pd.Series(np.argmax(np.array(F), 1) == hi, r.index).shift(1); o = ~tr; g, s = r[o], st[o].astype(bool)   # FILTERED states, next-day outcome
    return {"next_day_std_high_state": float(g[s].std()), "next_day_std_low_state": float(g[~s].std()), "levene_p": float(stats.levene(g[s], g[~s]).pvalue), "next_day_mean_high_state": float(g[s].mean()), "next_day_mean_low_state": float(g[~s].mean()), "mean_diff_p": float(stats.ttest_ind(g[s], g[~s], equal_var=False).pvalue)}


def fib_time(mk):
    """Do pivots cluster 13/21/34/55/89 bars after a major pivot more than at neighbouring counts?"""
    d = resample(store.load(mk, "dev"), "1h"); h, l = d.high.values, d.low.values; piv = lambda x, L, f: np.array([i for i in range(L, len(x) - L) if x[i] == f(x[i - L:i + L + 1])]); major = np.concatenate([piv(h, 48, np.max), piv(l, 48, np.min)]); minor = np.zeros(len(h) + 200); minor[piv(h, 5, np.max)] = 1; minor[piv(l, 5, np.min)] = 1
    fib = [13, 21, 34, 55, 89]; oth = [k for k in range(10, 95) if min(abs(k - z) for z in fib) > 1]; A, B = np.array([minor[major + k] for k in fib]), np.array([minor[major + k] for k in oth])
    return {"pivot_rate_at_fib_counts": float(A.mean()), "pivot_rate_other_counts": float(B.mean()), "n_major": len(major), "p_value": float(stats.fisher_exact([[A.sum(), A.size - A.sum()], [B.sum(), B.size - B.sum()]]).pvalue)}


if __name__ == "__main__":
    mk = sys.argv[1]; out = {"trend": trend(mk), "volatility": volatility(mk), "hmm": hmm(mk), "fib_time_zones": fib_time(mk)}; ledger.save(f"slow_study_{mk}", out)
    print(mk); print(pd.DataFrame({k: {"dev_SR": v["dev"]["sharpe"], "dev_p": v["dev"]["p_value_gt0"], "dev_DD": v["dev"]["max_drawdown"], "val_SR": v["val"]["sharpe"], "val_ret": v["val"]["total_return"]} for k, v in out["trend"].items()}).T.round(2)); print({k: out[k] for k in ("volatility", "hmm", "fib_time_zones")})
