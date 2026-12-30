"""All price-only methods on real XAU/USD. Rules fixed in lab_results/gold_methods_spec.json.
Usage: python -m astra_lab.experiments.gold_methods select TF | freeze | final"""
from __future__ import annotations
import json, sys
import numpy as np, pandas as pd
from scipy import stats
from astra_lab.baseline import resample
from astra_lab.config import DATA, RESULTS, SEED
from astra_lab.experiments import ledger, slow_study as L
from astra_lab.experiments.gold_history import load
from astra_lab.features import indicators as I
from astra_lab.signals.library import build
from astra_lab.sim.engine import simulate
from astra_lab.stats.metrics import bh_fdr, block_bootstrap_mean, summarize

SPEC, COST, TFS, SPLIT = RESULTS / "gold_methods_spec.json", 1e-4, ("15min", "1h", "4h"), pd.Timestamp("2020-01-01", tz="UTC")
SKIP = {"volume", "orderflow", "derivatives"}; FROZEN = RESULTS / "gold_methods_finalists.json"


def frame(tf: str) -> pd.DataFrame:
    d = load(); d["volume"] = 1.0; d["taker_buy_volume"] = 0.5; d = d[d.index < "2026-01-01"]; return d if tf == "15min" else resample(d, tf)


def library(d: pd.DataFrame) -> dict:
    lib = {k: v for k, v in build(d).items() if v[0] not in SKIP and k != "wyckoff_spring"}; rng = np.random.default_rng(SEED)
    lib["random_entry"] = ("placebo", np.where(rng.random(len(d)) < 0.03, rng.choice([-1, 1], len(d)), 0).astype(np.int8)); return lib


def run(d, sig, mask, cost=COST): return simulate(d, np.where(mask, sig, 0).astype(np.int8), 2.5 * I.atr(d.high.values, d.low.values, d.close.values), 1.5, 96, cost)
def pval(x) -> float: return float(stats.ttest_1samp(x, 0, alternative="greater").pvalue) if len(x) > 5 else 1.0


def select(tf: str) -> None:
    d = frame(tf); d = d[d.index < SPLIT]; m = d.index >= "2010-01-01"; rows = []      # the later years are cut off, not just masked
    for name, (fam, sig) in library(d).items():
        t = run(d, sig, m); s = summarize(t, None, 500); r = {"tf": tf, "method": name, "family": fam, "trades": len(t), "win_rate": s["win_rate"], "gross_r": float(t.gross_r.mean()), "net_r": float(t.net_r.mean()), "p": pval(t.net_r)}
        rows.append(r); ledger.record(f"gold_methods_{tf}", "select", {"market": "XAUUSD_HIST", "tf": tf, "method": name}, s)
    (DATA / f"gold_methods_{tf}.json").write_text(json.dumps(rows))


def freeze() -> None:
    if FROZEN.exists(): raise SystemExit("finalists already frozen")
    a = pd.DataFrame(sum((json.loads((DATA / f"gold_methods_{tf}.json").read_text()) for tf in TFS), [])); z = a[a.family != "placebo"].copy(); z["fdr"] = bh_fdr(z.p); z = z.sort_values("p"); f = z[z.fdr & (z.net_r > 0)]
    if len(f) < 3: f = pd.concat([f, z[~z.fdr & (z.net_r > 0) & (z.trades >= 100)].head(3 - len(f))])
    out = {"tests": len(z), "nominal_p05": int((z.p < .05).sum()), "expected_by_chance": round(len(z) * .05, 1), "net_positive": int((z.net_r > 0).sum()), "fdr_pass": int(z.fdr.sum()), "finalists": f.to_dict("records"), "all": a.sort_values("p").to_dict("records")}
    FROZEN.write_text(json.dumps(ledger.js(out), indent=1)); print({k: v for k, v in out.items() if k not in ("finalists", "all")}); print(a.sort_values("p").head(12).round(4).to_string()); print("FINALISTS\n", f.round(4).to_string()); print(a.groupby(["tf", "family"]).net_r.mean().unstack(0).round(3).to_string())
    print("gross\n", a.groupby(["tf", "family"]).gross_r.mean().unstack(0).round(3).to_string())


def final() -> None:
    out = json.loads(FROZEN.read_text()); res = []
    if (RESULTS / "gold_methods_final.json").exists(): raise SystemExit("final period already used")
    for w in out["finalists"]:
        d = frame(w["tf"]); t = run(d, library(d)[w["method"]][1], d.index >= SPLIT); s = summarize(t); y = t.net_r.groupby(pd.DatetimeIndex(t.entry_time).year).mean()
        r = {"tf": w["tf"], "method": w["method"], "trades": len(t), "win_rate": s["win_rate"], "gross_r": float(t.gross_r.mean()), "net_r": float(t.net_r.mean()), "ci": s["expectancy_ci"], "p": pval(t.net_r), "total_r": float(t.net_r.sum()), "by_year": {str(k): float(v) for k, v in y.items()}, "selected_net_r": w["net_r"], "fdr": w["fdr"]}
        res.append(r); ledger.record("gold_methods_final", "final", {"market": "XAUUSD_HIST", "tf": w["tf"], "method": w["method"]}, s)
    worst = 0.0
    for k, i in enumerate(sorted(range(len(res)), key=lambda i: res[i]["p"])): worst = max(worst, min(1, res[i]["p"] * (len(res) - k))); res[i]["holm_p"] = worst; res[i]["pass"] = bool(worst < .05 and sum(v > 0 for v in res[i]["by_year"].values()) >= 4)
    q = load(); q.index = q.index + pd.Timedelta(hours=2); d = L.daily(q[q.index < "2026-01-01"]); d = d[d.index.day_of_week < 5]; W = L.weights(d); day = {}   # +2h: Sunday's opening hours belong to Monday
    for k in ("tsmom_ensemble_ls", "tsmom_ensemble_long", "buy_hold", "buy_hold_voltarget"):
        r = L.pnl(d, W[k], COST); day[k] = {}
        for n, m in (("2010-2019", (d.index >= "2010-01-01") & (d.index < SPLIT)), ("2020-2025", d.index >= SPLIT)):
            x = r[m]; b = block_bootstrap_mean(x.values, 2000, 20); sd = x.std(); e = (1 + x).cumprod(); fin = x - 0.03 / 260 * np.abs(np.r_[0, W[k][:-1]])[m]
            day[k][n] = {"total_return": float(e.iloc[-1] - 1), "sharpe": float(x.mean() / sd * 260 ** .5), "sharpe_ci": [float(v / sd * 260 ** .5) for v in np.percentile(b, [2.5, 97.5])], "max_drawdown": float((e / e.cummax() - 1).min()), "total_return_with_3pct_financing": float((1 + fin).prod() - 1)}
        ledger.record("gold_methods_final", "final", {"market": "XAUUSD_HIST", "rule": k}, day[k]["2020-2025"])
    ledger.save("gold_methods_final", {"finalists": res, "daily": day}); print(pd.DataFrame(res).drop(columns="by_year").round(3).to_string()); print({r["method"] + r["tf"]: {k: round(v, 2) for k, v in r["by_year"].items()} for r in res}); [print(k, n, {a: np.round(b, 2).tolist() for a, b in v.items()}) for k, z in day.items() for n, v in z.items()]


if __name__ == "__main__": {"select": lambda: select(sys.argv[2]), "freeze": freeze, "final": final}[sys.argv[1]]()
