"""One confirmatory test of the unchanged v1 rules on real XAU/USD 2010-2025. Rules fixed in lab_results/gold_history_spec.json.

Data (not redistributed): https://huggingface.co/datasets/vichetkao/xauusd_dataset_2026 -> data/external_gold/xauusd_M15.parquet"""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from astra_lab import baseline as B
from astra_lab.config import DATA, RESULTS, SEED
from astra_lab.experiments import ledger
from astra_lab.sim.engine import simulate
from astra_lab.stats.metrics import block_bootstrap_mean, summarize


def load() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "external_gold" / "xauusd_M15.parquet"); d.index = pd.DatetimeIndex(d.pop("time_utc")); d["volume"] = 0.0
    return d[["open", "high", "low", "close", "volume"]].sort_index()


def quality(d: pd.DataFrame) -> dict:
    o = {"bars": len(d), "duplicates": int(d.index.duplicated().sum()), "invalid_ohlc": int(((d.high < d[["open", "close"]].max(axis=1)) | (d.low > d[["open", "close"]].min(axis=1)) | (d.low <= 0)).sum()),
         "moves_over_3pct": int((d.close.pct_change().abs() > 0.03).sum()), "bars_per_year": {str(k): int(v) for k, v in d.groupby(d.index.year).size().items()}, "cross_check": {}}
    r = np.log(d.close).diff()
    for mk in ("PAXG", "XAU_PERP"):                      # 1h returns against independent sources at several clock shifts: the peak must be at 0
        p = pd.read_parquet(DATA / f"{mk}_15m.parquet"); a = np.log(p.close).diff()
        a, b = a.resample("1h").sum(), r.resample("1h").sum(min_count=4); b = b[b.index < "2026-01-10"].dropna(); x = {}
        for k in (-2, -1, 0, 1, 2): j = pd.concat([a, b.shift(freq=f"{k}h")], axis=1).dropna(); x[str(k)] = round(float(j.corr().iloc[0, 1]), 3)
        o["cross_check"][mk] = {"hours": len(j), "corr_by_shift_hours": x}
    return o


def main() -> None:
    spec = json.loads((RESULTS / "gold_history_spec.json").read_text()); d = load(); out = {"spec": spec, "quality": quality(d)}; print(json.dumps(out["quality"], indent=1))
    g = B.signals(d); m = (d.index >= "2010-01-01") & (d.index < "2026-01-01"); sig = np.where(m, g.sig, 0).astype(np.int8); keep = lambda r: {k: r[k] for k in ("trades", "win_rate", "win_rate_ci", "gross_expectancy_r", "expectancy_r", "expectancy_ci", "p_value_gt0")}
    out["by_cost"] = {}
    for bps in [0, 0.5, spec["primary_cost_bps_per_side"], 2, 3.5]:
        t = simulate(d, sig, g.stop_dist, 1.5, 96, bps / 1e4); r = keep(summarize(t)) | {"total_r": float(t.net_r.sum())}; out["by_cost"][str(bps)] = r; ledger.record("gold_history", "confirmatory", {"market": "XAUUSD_HIST", "method": "astra_v1", "cost_bps": bps}, r)
        if bps == spec["primary_cost_bps_per_side"]: T = t
    y = pd.DatetimeIndex(T.entry_time).year
    out["by_year"] = {str(k): {"trades": len(v), "win_rate": float((v.net_r > 0).mean()), "gross_r": float(v.gross_r.mean()), "net_r": float(v.net_r.mean()), "total_r": float(v.net_r.sum())} for k, v in T.groupby(y)}
    out["by_side"] = {n: {"trades": int((T.side == s).sum()), "net_r": float(T.net_r[T.side == s].mean()), "gross_r": float(T.gross_r[T.side == s].mean())} for n, s in (("long", 1), ("short", -1))}
    eq = T.net_r.cumsum(); out["worst_drawdown_r"] = float((eq - eq.cummax().clip(lower=0)).min())
    rng = np.random.default_rng(SEED); hr = d.index.hour; ok = m & (hr >= 6) & (hr < 21); R = []
    for _ in range(40): s = np.where(ok & (rng.random(len(d)) < 0.012), rng.choice([-1, 1], len(d)), 0).astype(np.int8); R.append(simulate(d, s, g.stop_dist, 1.5, 96, 0.0).gross_r.mean())
    out["random_entry_gross_r"] = {"mean": float(np.mean(R)), "p5": float(np.percentile(R, 5)), "p95": float(np.percentile(R, 95)), "runs": len(R)}
    p = out["by_cost"][str(spec["primary_cost_bps_per_side"])]; pos = sum(v["net_r"] > 0 for v in out["by_year"].values()); out["positive_years"] = f"{pos}/{len(out['by_year'])}"
    out["verdict"] = "PASS" if p["expectancy_ci"][0] > 0 and pos >= 10 else "FAIL" if p["expectancy_r"] <= 0 else "INCONCLUSIVE"
    ledger.save("gold_history", out); print(pd.DataFrame(out["by_cost"]).T.to_string()); print(pd.DataFrame(out["by_year"]).T.round(3).to_string()); print({k: out[k] for k in ("by_side", "worst_drawdown_r", "random_entry_gross_r", "positive_years", "verdict")})


if __name__ == "__main__": main()
