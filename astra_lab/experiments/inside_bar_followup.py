"""EXPLORATORY stress test of the one last-batch pass (inside bar break, XAUUSD 4h). No parameter is changed. Checks listed before running:
1 unseen 2026 OANDA gold; 2 same years on OANDA prices; 3 other 4h bar start times; 4 random entries with the same buys and sells; 5 long/short split; 6 cost."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from astra_lab.config import RESULTS
from astra_lab.experiments import multi_market as MM
from astra_lab.experiments.gold_history import load
from astra_lab.features import indicators as I
from astra_lab.signals.patterns import candles
from astra_lab.stats.metrics import block_bootstrap_mean

T = lambda s: pd.Timestamp(s, tz="UTC"); P = {"2010-2019": (T("2010-01-01"), T("2020-01-01")), "2020-2025": (T("2020-01-01"), T("2026-01-01")), "2026": (T("2026-01-01"), T("2027-01-01"))}


def prep(h, off=0):
    x = h[["open", "high", "low", "close"]].resample("4h", offset=f"{off}h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna(); a = I.atr(x.high.values, x.low.values, x.close.values)
    return {"name": "XAUUSD", "x": x, "dist": 2.5 * a}, candles(x.open.values, x.high.values, x.low.values, x.close.values, a)["inside_bar_break"]


def main() -> None:
    src = {"histdata": load(), "oanda": MM.hourly("XAUUSD")}; out = {"label": __doc__.split(".")[0], "offsets": {}, "detail": {}}; rng = np.random.default_rng(0)
    for s, h in src.items():
        for off in range(4):
            m, sig = prep(h, off)
            for p, (lo, hi) in P.items():
                if s == "histdata" and p == "2026": continue
                t = MM.trades(m, sig, lo, hi); out["offsets"].setdefault(p, {})[f"{s}+{off}h"] = [len(t), round(float(t.net_r.mean()), 3)]
                if off or s != "oanda": continue
                ix = m["x"].index; j = np.flatnonzero((ix >= lo) & (ix < hi)); nl, ns = int((sig[j] == 1).sum()), int((sig[j] == -1).sum()); g = []
                for _ in range(500): z = np.zeros(len(ix), np.int8); q = rng.choice(j, nl + ns, replace=False); z[q[:nl]] = 1; z[q[nl:]] = -1; g.append(MM.trades(m, z, lo, hi).net_r.mean())
                b = np.percentile(block_bootstrap_mean(t.net_r.values, 4000, 20), [2.5, 97.5]); eq = t.net_r.cumsum(); keep = MM.UNIVERSE["XAUUSD"]; cost = {}
                for c in (0.0, 1.0, 2.0, 3.5): MM.UNIVERSE["XAUUSD"] = (keep[0], keep[1], c); cost[str(c)] = round(float(MM.trades(m, sig, lo, hi).net_r.mean()), 3)
                MM.UNIVERSE["XAUUSD"] = keep; out["detail"][p] = {"trades": len(t), "win_rate": round(float((t.net_r > 0).mean()), 3), "net_r": round(float(t.net_r.mean()), 3), "ci": b.round(3).tolist(), "total_r": round(float(t.net_r.sum()), 1), "worst_drawdown_r": round(float((eq - eq.cummax().clip(lower=0)).min()), 1), "random_same_mix_mean": round(float(np.mean(g)), 3), "share_random_as_good": round(float((np.array(g) >= t.net_r.mean()).mean()), 3), "long": [int((t.side == 1).sum()), round(float(t.net_r[t.side == 1].mean()), 3)], "short": [int((t.side == -1).sum()), round(float(t.net_r[t.side == -1].mean()), 3)], "by_cost_bps": cost}
    (RESULTS / "inside_bar_followup.json").write_text(json.dumps(out, indent=1))
    for p in P: print(p, out["offsets"][p]); print("   ", out["detail"][p])


if __name__ == "__main__": main()
