"""Final batch of methods. Rules fixed in lab_results/last_batch_spec.json. Usage: python -m astra_lab.experiments.last_batch select gold|pooled ; then final gold|pooled"""
from __future__ import annotations
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from astra_lab.baseline import resample
from astra_lab.config import RESULTS, SEED
from astra_lab.data.multi_market import UNIVERSE
from astra_lab.experiments import ledger, multi_market as MM
from astra_lab.experiments.gold_history import load
from astra_lab.experiments.gold_methods import pval
from astra_lab.features import indicators as I
from astra_lab.signals.patterns import build
from astra_lab.stats.metrics import bh_fdr, block_bootstrap_mean

G, END = "XAUUSD", {"gold": pd.Timestamp("2026-01-01", tz="UTC"), "pooled": pd.Timestamp("2027-01-01", tz="UTC")}


def bars(name: str, tf: str, fam: str) -> pd.DataFrame:
    d = load() if fam == "gold" else MM.hourly(name); return d if tf == ("15min" if fam == "gold" else "1h") else resample(d.assign(volume=1.0, taker_buy_volume=.5), tf)


def job(a: tuple) -> pd.DataFrame:
    name, tf, fam, lo, hi, keep = a; d = bars(name, tf, fam); d = d[d.index < hi]; sig = build(d, tf != "4h"); rng = np.random.default_rng([SEED, list(UNIVERSE).index(name)]); sig["random_entry"] = np.where(rng.random(len(d)) < .02, rng.choice([-1, 1], len(d)), 0)
    m = {"name": name, "x": d, "dist": 2.5 * I.atr(d.high.values, d.low.values, d.close.values)}; T = [MM.trades(m, s, lo, hi).assign(method=k, tf=tf) for k, s in sig.items() if keep is None or k == "random_entry" or f"{k}|{tf}" in keep]
    return pd.concat([t for t in T if len(t)], ignore_index=True)[["method", "tf", "market", "entry_time", "exit_time", "gross_r", "net_r"]]


def table(T: pd.DataFrame, fam: str, lo, hi) -> pd.DataFrame:
    weeks = pd.date_range(lo, min(hi, T.exit_time.max()), freq="W-SUN", tz="UTC"); R = []
    for (k, tf), t in T.groupby(["method", "tf"]):
        w = t.set_index(pd.DatetimeIndex(t.exit_time)).net_r.resample("W-SUN").sum().reindex(weeks, fill_value=0.0); pm = t.groupby("market").net_r.mean(); y = t.net_r.groupby(pd.DatetimeIndex(t.entry_time).year).mean()
        ci = np.percentile(block_bootstrap_mean(t.sort_values("entry_time").net_r.values, 2000, 20 if fam == "gold" else 200), [2.5, 97.5])
        R.append({"method": k, "tf": tf, "trades": len(t), "win_rate": float((t.net_r > 0).mean()), "gross_r": float(t.gross_r.mean()), "net_r": float(t.net_r.mean()), "ci": ci.tolist(), "p": pval(t.net_r) if fam == "gold" else MM.test(w)["p"], "markets_positive": int((pm > 0).sum()), "markets": len(pm), "by_year": {str(a): float(b) for a, b in y.items()}})
    return pd.DataFrame(R)


def study(stage: str, fam: str, keep=None) -> pd.DataFrame:
    lo, hi = (MM.START, MM.SPLIT) if stage == "select" else (MM.SPLIT, END[fam]); names = [G] if fam == "gold" else [n for n in UNIVERSE if n != G]; tfs = ("15min", "1h", "4h") if fam == "gold" else ("1h", "4h")
    J = [(n, tf, fam, lo, hi, keep) for tf in tfs for n in names if keep is None or any(k.endswith("|" + tf) for k in keep)]
    with ProcessPoolExecutor(3) as ex: return table(pd.concat(ex.map(job, J), ignore_index=True), fam, lo, hi)


def main(stage: str, fam: str) -> None:
    sel, out = RESULTS / f"last_batch_{fam}_select.json", RESULTS / f"last_batch_{fam}_{stage}.json"
    if out.exists(): raise SystemExit(f"{stage} {fam} was already run; results are frozen")
    keep = [f"{f['method']}|{f['tf']}" for f in json.loads(sel.read_text())["finalists"]] if stage == "final" else None
    if keep == []: raise SystemExit("no finalists")
    R = study(stage, fam, keep); z = R[R.method != "random_entry"].copy()
    if stage == "select":
        z["fdr"] = bh_fdr(z.p); f = z[z.fdr & (z.net_r > 0)]; label = "passed"
        if not len(f): label = "exploratory"; f = z[(z.net_r > 0) & (z.trades >= 100)].sort_values("p").head(1)
        extra = {"tests": len(z), "nominal_p05": int((z.p < .05).sum()), "expected_by_chance": round(.05 * len(z), 1), "fdr_pass": int(z.fdr.sum()), "label": label, "finalists": f.to_dict("records")}
    else:
        z = z.sort_values("p"); z["holm_p"] = np.minimum(1, np.maximum.accumulate(z.p.values * (len(z) - np.arange(len(z))))); z["pass"] = [bool(r.holm_p < .05 and (sum(v > 0 for v in r.by_year.values()) >= 4 if fam == "gold" else r.markets_positive / r.markets >= .6)) for r in z.itertuples()]; extra = {"finalists": z.to_dict("records")}
    for r in R.to_dict("records"): ledger.record(f"last_batch_{fam}", stage, {"method": r["method"], "tf": r["tf"]}, {k: v for k, v in r.items() if k != "by_year"})
    out.write_text(json.dumps(ledger.js(extra | {"all": R.sort_values("p").to_dict("records")}), indent=1)); pd.set_option("display.width", 220); print(fam, stage, {k: v for k, v in extra.items() if k != "finalists"}); print(R.sort_values("p").drop(columns=["by_year", "ci"]).round(4).to_string()); print("FINALISTS", keep or [f"{r['method']}|{r['tf']}" for r in extra["finalists"]]); print(z.drop(columns=["by_year"]).round(4).to_string() if stage == "final" else "")


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
