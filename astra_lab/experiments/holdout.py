"""Phase 8: open 2026 for the frozen specification. Usage: python -m astra_lab.experiments.holdout signals|ml_BTC|ml_PAXG"""
from __future__ import annotations
import json, sys, warnings
import numpy as np, pandas as pd
from astra_lab import baseline as B
from astra_lab.config import DATA, RESULTS, config_hash
from astra_lab.data import store
from astra_lab.experiments import ledger, slow_study as L
from astra_lab.features import indicators as I
from astra_lab.signals.library import build
from astra_lab.sim.engine import equity, simulate
from astra_lab.stats.metrics import block_bootstrap_mean, summarize

warnings.filterwarnings("ignore")


def spec():
    s = json.loads((RESULTS / "frozen_spec.json").read_text()); h = s.pop("spec_hash")
    if config_hash(s) != h: raise RuntimeError("frozen_spec.json was edited after freezing")
    return s, h


def signals() -> None:
    s, h = spec(); out = {"spec_hash": h, "watchlist": [], "transfer_gold_perp": [], "daily": {}, "volatility": {}}; x = s["exit"]
    for w in s["watchlist"]:
        for mk in (w["market"], s["transfer_market"], "PAXG"):
            d = B.resample(store.load(mk, "holdout", "frozen_spec", h), w["tf"]); f = store.funding(mk); m = d.index >= store.VAL_END; oi = pd.read_parquet(DATA / "BTC_oi.parquet") if mk == "BTC" else None
            t = simulate(d, np.where(m, build(d, f, oi)[w["method"]][1], 0), x["stop_atr"] * I.atr(d.high.values, d.low.values, d.close.values), x["tp_r"], x["max_hold"], store.cost(mk), f); r = {"market": mk, "tf": w["tf"], "method": w["method"], **summarize(t, equity(t, d.index[m]))}
            out["watchlist" if mk == w["market"] else "transfer_gold_perp"].append(r); ledger.record("holdout", "holdout", {"market": mk, **w}, r)
    p = sorted((r["p_value_gt0"], i) for i, r in enumerate(out["watchlist"])); worst = 0                          # Holm step-down
    for k, (v, i) in enumerate(p): worst = max(worst, min(1, v * (len(p) - k))); out["watchlist"][i]["holm_p"] = worst
    for mk in s["daily_markets"]:
        d = L.daily(store.load(mk, "holdout", "frozen_spec", h)); f = store.funding(mk); W = L.weights(d); R = {k: (z := L.pnl(d, W[k], store.cost(mk), f))[z.index >= store.VAL_END] for k in s["daily_rules"]}
        for k, r in R.items(): b = block_bootstrap_mean((r - R["buy_hold_voltarget"]).values, 2000, 20); R_ = L.stat(r) | {"p_beats_voltarget_hold": float((b <= 0).mean())}; out["daily"].setdefault(mk, {})[k] = R_; ledger.record("holdout", "holdout", {"market": mk, "rule": k}, R_)
        load = store.load; store.load = lambda m_, *_: load(m_, "holdout", "frozen_spec", h); v = L.volatility(mk); store.load = load; out["volatility"][mk] = v
    # EXPLORATORY (not pre-registered): v1 on a CFD-like weekday calendar under several all-in cost levels
    d = store.load("XAU_PERP", "holdout", "baseline_v1_unmodified", "pine_v1.0"); wd = d.index.day_of_week; d = d[(wd < 5) & ~((wd == 4) & (d.index.hour >= 22))]; g = B.signals(d); out["exploratory_gold_cost"] = []
    for bps in (0, 0.5, 1, 2, 3.5, 6.2): t = simulate(d, g.sig, g.stop_dist, 1.5, 96, bps / 1e4); r = summarize(t); out["exploratory_gold_cost"].append({"cost_bps_per_side": bps, **{k: r[k] for k in ("trades", "win_rate", "win_rate_ci", "gross_expectancy_r", "expectancy_r", "expectancy_ci", "verdict")}})
    q = store.load("PAXG", "holdout", "baseline_v1_unmodified", "pine_v1.0"); g = B.signals(q); m = q.index >= store.VAL_END; t = simulate(q, np.where(m, g.sig, 0), g.stop_dist); r = summarize(t); out["exploratory_paxg_2026_zero_cost"] = {k: r[k] for k in ("trades", "win_rate", "expectancy_r", "expectancy_ci")}
    ledger.save("holdout", out)
    c = ["market", "method", "trades", "win_rate", "gross_expectancy_r", "expectancy_r", "expectancy_ci", "p_value_gt0", "verdict"]; print(pd.DataFrame(out["watchlist"])[c + ["holm_p"]].round(3).to_string()); print(pd.DataFrame(out["transfer_gold_perp"])[c].round(3).to_string())
    for mk, v in out["daily"].items(): print(mk, pd.DataFrame(v).T[["total_return", "sharpe", "sharpe_ci", "max_drawdown", "p_beats_voltarget_hold"]].to_string())
    print(json.dumps(ledger.js({k: out[k] for k in ("exploratory_gold_cost", "exploratory_paxg_2026_zero_cost")}))); print({k: {a: round(b["qlike"], 3) for a, b in v.items() if a[0] != "_"} for k, v in out["volatility"].items()})


def ml(mk) -> None:
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
    from astra_lab.ml import study as T
    s, h = spec(); X, y, fwd = T.make(store.load(mk, "holdout", "frozen_spec", h), store.funding(mk)); te = X.index >= store.VAL_END; end = int(np.argmax(te)) - T.H - 1; cut = int(end * .85); sc = StandardScaler().fit(X.values[:cut - T.H]); Z = np.clip(sc.transform(X.values), -6, 6); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))[:, None]; P = []
    for n, m in T.tabular().items(): m.fit(Z[:cut - T.H], y.values[:cut - T.H]); P.append(LogisticRegression().fit(lg(m.predict_proba(Z[cut:end])[:, 1]), y.values[cut:end]).predict_proba(lg(m.predict_proba(Z[te])[:, 1]))[:, 1])
    r = T.score(np.mean(P, 0), y.values[te], fwd.values[te], np.full(te.sum(), y.values[:end].mean()), store.cost(mk)); ledger.record("holdout", "holdout", {"market": mk, "model": "ensemble_mean"}, r); ledger.save(f"holdout_ml_{mk}", {"ensemble_mean": r}); print("ML", mk, ledger.js(r))


if __name__ == "__main__": signals() if sys.argv[1] == "signals" else ml(sys.argv[1][3:])
