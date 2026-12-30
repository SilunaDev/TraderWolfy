"""Weekly equity/drawdown curves for the dashboard: v1 vs frozen hypotheses vs benchmarks (after costs)."""
import json
import numpy as np, pandas as pd
from astra_lab import baseline as B
from astra_lab.config import DATA, RESULTS
from astra_lab.data import store
from astra_lab.experiments import ledger, slow_study as L
from astra_lab.features import indicators as I
from astra_lab.signals.library import build
from astra_lab.sim.engine import equity, simulate


def main() -> None:
    h = json.loads((RESULTS / "frozen_spec.json").read_text())["spec_hash"]; out = {}
    for mk in ("BTC", "PAXG"):
        df = store.load(mk, "holdout", "frozen_spec", h); f = store.funding(mk); s = B.signals(df); C = {"ASTRA v1 (fair simulation)": equity(simulate(df, s.sig, s.stop_dist, 1.5, 96, store.cost(mk), f), df.index)}
        d = B.resample(df, "4h"); a = I.atr(d.high.values, d.low.values, d.close.values); lib = build(d, f, pd.read_parquet(DATA / "BTC_oi.parquet") if mk == "BTC" else None); C["Donchian-20 4h"] = equity(simulate(d, lib["donchian_20"][1], 2.5 * a, 1.5, 96, store.cost(mk), f), d.index)
        g = L.daily(df); W = L.weights(g)
        for n, k in (("Trend ensemble (daily, long/short)", "tsmom_ensemble_ls"), ("Buy & hold (vol-targeted)", "buy_hold_voltarget")): C[n] = (1 + L.pnl(g, W[k], store.cost(mk), f)).cumprod()
        E = pd.DataFrame(C).ffill().dropna(); D = E / np.maximum(E.cummax(), 1) - 1; w = E.resample("W").last(); out[mk] = {"dates": [str(x.date()) for x in w.index], "equity": {k: w[k].round(4).tolist() for k in w}, "drawdown": {k: D[k].resample("W").min().round(4).tolist() for k in w}}
    ledger.save("equity_curves", out); print({k: {n: v[-1] for n, v in x["equity"].items()} for k, x in out.items()})


if __name__ == "__main__": main()
