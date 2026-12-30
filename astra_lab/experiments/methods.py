"""Phase 6: every methodology alone, identical data / exits / costs. Usage: python -m astra_lab.experiments.methods MARKET TF"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from astra_lab.baseline import resample, signals
from astra_lab.config import DATA, SEED
from astra_lab.data import store
from astra_lab.experiments import ledger
from astra_lab.features import indicators as I
from astra_lab.sim.engine import equity, simulate
from astra_lab.stats.metrics import summarize

EXIT = {"stop_atr": 2.5, "tp_r": 1.5, "max_hold": 96}


def main(mk: str, tf: str) -> None:
    df = store.load(mk, "val"); df = df if tf == "15min" else resample(df, tf); f = store.funding(mk)
    oi = pd.read_parquet(DATA / "BTC_oi.parquet") if mk == "BTC" else None
    from astra_lab.signals.library import build
    lib = build(df, f, oi); lib["astra_v1_baseline"] = ("baseline", signals(df, htf=("1h", "4h") if tf == "15min" else ("4h", "1D") if tf == "1h" else ("1D", "1D")).sig.values)
    dist = EXIT["stop_atr"] * I.atr(df.high.values, df.low.values, df.close.values)
    dev, val = df.index < store.DEV_END, df.index >= store.DEV_END
    rng = np.random.default_rng(SEED); rnd = np.where(rng.random(len(df)) < 0.03, rng.choice([-1, 1], len(df)), 0)
    lib["random_entry"] = ("placebo", rnd.astype(np.int8)); rows = []
    for name, (fam, sig) in lib.items():
        for stage, mask in (("dev", dev), ("val", val)):
            t = simulate(df, np.where(mask, sig, 0), dist, EXIT["tp_r"], EXIT["max_hold"], store.cost(mk), f)
            s = summarize(t, equity(t, df.index[mask]), 1000); cfg = {"market": mk, "tf": tf, "method": name, "family": fam, **EXIT}
            ledger.record(f"methods_{mk}_{tf}", stage, cfg, s); rows.append({**cfg, "stage": stage, **s})
    pd.DataFrame(rows).to_json(DATA / f"methods_{mk}_{tf}.json", orient="records")
    d = pd.DataFrame(rows); d = d[d.stage == "dev"].sort_values("gross_expectancy_r", ascending=False)
    print(mk, tf); print(d[["method", "trades", "win_rate", "gross_expectancy_r", "cost_r_mean", "expectancy_r", "p_value_gt0"]].iloc[[0, 1, 2, 3, -1]].round(3).to_string(index=False))


if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
