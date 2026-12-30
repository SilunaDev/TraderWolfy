"""Walk-forward selection, overfitting probability, sensitivity, missing data, Monte Carlo - dev + validation data only."""
from __future__ import annotations
import itertools, json, sys
import numpy as np, pandas as pd
from astra_lab.baseline import resample, signals
from astra_lab.config import DATA, RESULTS, SEED
from astra_lab.data import store
from astra_lab.experiments import ledger
from astra_lab.features import indicators as I
from astra_lab.signals.library import build
from astra_lab.sim.engine import simulate
from astra_lab.stats.metrics import block_bootstrap_mean, deflated_sharpe, monte_carlo_drawdown, summarize


def prepare(mk, tf, df=None):
    df = store.load(mk, "val") if df is None else df; df = df if tf == "15min" else resample(df, tf)
    return df, build(df, store.funding(mk), pd.read_parquet(DATA / "BTC_oi.parquet") if mk == "BTC" else None), I.atr(df.high.values, df.low.values, df.close.values)


def main(mk) -> None:
    out = {}; f = store.funding(mk); M = {}
    for tf in ("1h", "4h"):
        df, lib, a = prepare(mk, tf)
        for n, (fam, s) in lib.items():
            if fam != "placebo": M[f"{n}@{tf}"] = simulate(df, s, 2.5 * a, 1.5, 96, store.cost(mk), f)[["exit_time", "net_r"]]
    yr = {k: t.groupby(pd.DatetimeIndex(t.exit_time).year).net_r.agg(["sum", "count", list]) for k, t in M.items()}; wf = []; pooled = []
    for y in range(2022, 2026):                                     # pick the best past performer, trade it next year
        best, bt = None, -9
        for k, g in yr.items():
            p = np.concatenate([np.array(v) for v in g[g.index < y]["list"]] or [np.zeros(0)])
            if p.size >= 30 and (t := p.mean() / p.std(ddof=1) * p.size ** .5) > bt: best, bt = k, t
        r = np.array(yr[best].loc[y, "list"]) if y in yr[best].index else np.zeros(0); pooled += list(r); wf.append({"year": y, "picked": best, "past_t": bt, "next_year_trades": len(r), "next_year_mean_net_r": float(r.mean()) if len(r) else None})
    b = block_bootstrap_mean(pooled, 2000); out["walk_forward_selection"] = {"folds": wf, "pooled_trades": len(pooled), "pooled_mean_net_r": float(np.mean(pooled)), "ci": [float(v) for v in np.percentile(b, [2.5, 97.5])]}
    # CSCV probability of backtest overfitting (Bailey et al. 2016), 12 calendar blocks
    lo, hi = min(t.exit_time.min() for t in M.values()), store.VAL_END; edges = pd.date_range(lo, hi, 13); B = np.array([[t.net_r[(t.exit_time >= edges[i]) & (t.exit_time < edges[i + 1])].sum() for i in range(12)] for t in M.values()]); lam = []
    for c in itertools.combinations(range(12), 6): o = [i for i in range(12) if i not in c]; k = B[:, list(c)].sum(1).argmax(); z = B[:, o].sum(1); lam.append((z < z[k]).mean())
    out["pbo"] = {"probability_of_backtest_overfitting": float((np.array(lam) < 0.5).mean()), "strategies": len(M), "splits": len(lam)}
    for w in [w for w in json.loads((RESULTS / "frozen_spec.json").read_text())["watchlist"] if w["market"] == mk]:
        df, lib, a = prepare(mk, w["tf"]); s = lib[w["method"]][1]; run = lambda d=2.5, t=1.5, h=96, c=1.0, sg=s, x=df, v=a: simulate(x, sg, d * v, t, h, store.cost(mk, c), f); base = run(); e = lambda t: {"n": len(t), "net_r": float(t.net_r.mean())}
        sr = [t.net_r.mean() / t.net_r.std() for t in M.values() if len(t) >= 30]; r = {"base": summarize(base), "by_year": {int(y): e(g) for y, g in base.groupby(pd.DatetimeIndex(base.exit_time).year)}, "exit_grid": [{"stop_atr": d, "tp_r": t, **e(run(d, t))} for d in (1.5, 2.0, 2.5, 3.0, 3.5) for t in (1.0, 1.5, 2.0, 3.0)],
             "cost": {f"{c}x": e(run(c=c)) for c in (0, 1, 2, 3)}, "one_bar_late": e(run(sg=np.r_[0, s[:-1]])), "monte_carlo": monte_carlo_drawdown(base.net_r), "deflated_sharpe_prob": deflated_sharpe(base.net_r, 233, float(np.var(sr)))}
        raw = store.load(mk, "val"); rng = np.random.default_rng(SEED); miss = {}
        for q in (0.01, 0.05):
            x, l2, v = prepare(mk, w["tf"], raw[rng.random(len(raw)) > q]); miss[f"{int(q*100)}pct_bars_missing"] = e(simulate(x, l2[w["method"]][1], 2.5 * v, 1.5, 96, store.cost(mk), f))
        r["missing_data"] = miss; g = r["exit_grid"]; r["exit_grid_positive_share"] = float(np.mean([z["net_r"] > 0 for z in g])); out[f"{w['method']}@{w['tf']}"] = r; ledger.record("robustness", "dev+val", w, {k: r[k] for k in ("cost", "one_bar_late", "missing_data", "deflated_sharpe_prob", "exit_grid_positive_share")})
        print(mk, w, {k: r[k] for k in ("by_year", "cost", "one_bar_late", "missing_data", "deflated_sharpe_prob", "exit_grid_positive_share", "monte_carlo")})
    ledger.save(f"robustness_{mk}", out); print(mk, out["walk_forward_selection"], out["pbo"])


if __name__ == "__main__": main(sys.argv[1])
