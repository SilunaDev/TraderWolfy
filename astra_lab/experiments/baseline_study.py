"""Phases 3-4: reproduce v1, measure tracker bias, evaluate v1 fairly, ablate its gates, audit the tracked trades."""
from __future__ import annotations
import numpy as np, pandas as pd
from astra_lab import baseline as B
from astra_lab.config import DATA, RESULTS, SEED
from astra_lab.data import store
from astra_lab.experiments import ledger
from astra_lab.sim.engine import equity, simulate
from astra_lab.stats.metrics import summarize, wilson

GATES = ["vol", "htf", "regime", "rsi", "adx", "disp", "session", "score"]


def main() -> None:
    out = {"fair": {}, "tracker_bias": {}, "ablation": {}, "score_vs_outcome": {}, "by_regime": {}}
    for mk in ("BTC", "PAXG", "XAU_PERP"):
        # v1 is fixed and unmodified, so scoring it on 2026 tunes nothing; the look is still logged.
        df = store.load(mk, "holdout", "baseline_v1_unmodified", "pine_v1.0"); f = store.funding(mk); s = B.signals(df); yr = df.index.year
        disp, log = B.pine_live_stats(df, s, str(df.index[0].date()))
        run = lambda m, c=1.0, sig=s.sig.values: simulate(df, np.where(m, sig, 0), s.stop_dist, 1.5, 96, store.cost(mk, c), f)
        out["fair"][mk] = {str(y): summarize(t := run(yr == y), equity(t, df.index[yr == y]), 1000) for y in sorted(set(yr)) if (yr == y).sum() > 3000}
        allm = np.ones(len(df), bool); t = run(allm); out["fair"][mk]["ALL"] = summarize(t, equity(t, df.index)); rng = np.random.default_rng(SEED)
        rnd = summarize(run(allm, sig=np.where(rng.random(len(df)) < 0.03, rng.choice([-1, 1], len(df)), 0).astype(np.int8)))
        w = t.gross_r > 0
        out["tracker_bias"][mk] = {"dashboard": disp, "discarded_pct": 100 * disp["overwritten"] / disp["signals"], "phantom_loss_on_signal_bar": int((log.code == -2).sum()),
            "wins_scored_when_stop_also_hit": int((log.code == 2).sum()), "fair_gross_win_rate": 100 * w.mean(), "fair_gross_ci": [100 * v for v in wilson(int(w.sum()), len(t))],
            "random_entry_gross_r": rnd["gross_expectancy_r"], "v1_gross_r": float(t.gross_r.mean()), "zero_cost": {k: summarize(run(allm, c))["expectancy_r"] for k, c in (("0x", 0), ("1x", 1), ("2x", 2))}}
        q = np.where(t.side > 0, s.q_bull.values[t.i], s.q_bear.values[t.i])
        out["score_vs_outcome"][mk] = [{"score": str(k), "n": len(g), "gross_win_rate": 100 * float((g.gross_r > 0).mean()), "gross_r": float(g.gross_r.mean())} for k, g in t.groupby(pd.cut(q, [74, 80, 85, 90, 95.5]), observed=True)]
        vp = s.volp.values[t.i]; hr = pd.DatetimeIndex(t.signal_time).hour
        lab = {"vol": pd.cut(vp, [-1, 25, 75, 95], labels=["LOW", "NORMAL", "HIGH"]), "session": pd.cut(hr, [5, 11, 15, 20], labels=["06-11 UTC", "12-15 UTC", "16-20 UTC"]), "side": np.where(t.side > 0, "LONG", "SHORT")}
        out["by_regime"][mk] = [{"dim": k, "bucket": str(b), "n": len(g), "gross_r": float(g.gross_r.mean()), "net_r": float(g.net_r.mean())} for k, v in lab.items() for b, g in t.groupby(v, observed=True)]
        if mk != "XAU_PERP":                                          # ablation: development period only
            d = df[df.index < store.DEV_END]; res = {}
            for g in ["none", *GATES]:
                x = B.signals(d, drop=frozenset([g])); r = summarize(simulate(d, x.sig, x.stop_dist, 1.5, 96, store.cost(mk), f), None, 500)
                res[g] = {k: r[k] for k in ("trades", "win_rate", "gross_expectancy_r", "expectancy_r", "expectancy_ci")}; ledger.record("baseline_ablation", "dev", {"market": mk, "gate_removed": g}, res[g])
            out["ablation"][mk] = res
    # individual audit: weekday-only calendar is the closest match to a spot/CFD chart
    d = pd.read_parquet(DATA / "repro_xau_15m.parquet"); d = d[:"2026-12-29 23:45"]; wd = d.index.day_of_week; d = d[(wd < 5) & ~((wd == 4) & (d.index.hour >= 22))]
    s = B.signals(d); summ, t = B.pine_live_stats(d, s, "2026-11-10"); rows = []
    for _, x in t.iterrows():
        one = np.zeros(len(d), np.int8); one[x.i] = x.side; r = simulate(d, one, s.stop_dist, 1.5, 96, store.cost("XAU_PERP"))
        if len(r) == 0: continue
        r = r.iloc[0]; z = s.iloc[x.i]; note = []
        if x.outcome == "OVERWRITTEN": note.append(f"indicator discarded it; true result {r.net_r:+.2f}R")
        if z.volp < 25: note.append("LOW-volatility entry (the 'no low vol' gate exists but is never applied)")
        if (r.reason == "STOP") and r.mfe_r < 0.5: note.append("never moved 0.5R in favour")
        if (r.reason == "STOP") and r.mfe_r >= 1: note.append("was +1R before reversing")
        stretch = abs(d.close.iloc[x.i] - pd.Series(d.close).ewm(span=20, adjust=False).mean().iloc[x.i]) / z.atr
        if stretch > 2: note.append(f"late entry: {stretch:.1f} ATR from EMA20")
        rows.append({"signal_utc": x.signal_time, "side": "BUY" if x.side > 0 else "SELL", "entry": x.entry, "stop": round(x.stop, 2), "tp1": round(x.tp1, 2), "indicator_says": x.outcome, "fair_reason": r.reason,
                     "fair_net_r": round(r.net_r, 2), "mae_r": round(r.mae_r, 2), "mfe_r": round(r.mfe_r, 2), "score": round(max(z.q_bull, z.q_bear), 1), "vol_pct": z.volp, "adx": round(z.adx, 1), "observations": "; ".join(note) or "none"})
    a = pd.DataFrame(rows); a.to_csv(RESULTS / "trade_audit.csv", index=False); out["audit"] = {"approx_dashboard": summ, "user_dashboard": {"signals": 28, "wins": 7, "losses": 14, "overwritten_implied": 7, "win_rate_ci": wilson(7, 21)}, "all_trades_mean_net_r": float(a.fair_net_r.mean())}
    ledger.save("baseline_study", out)
    for k in ("BTC", "PAXG", "XAU_PERP"):
        r = out["fair"][k]["ALL"]; print(k, {x: r[x] for x in ("trades", "win_rate", "gross_expectancy_r", "expectancy_r", "expectancy_ci", "verdict", "total_return")}); print("  ", out["tracker_bias"][k]); print("  ", out["score_vs_outcome"][k])
    print(out["ablation"]); print(out["audit"]); print(a[["signal_utc", "side", "indicator_says", "fair_net_r", "mfe_r", "observations"]].to_string())


if __name__ == "__main__": main()
