"""Keltner 4h, daily trend and method combinations across ~30 markets. Rules fixed in lab_results/multi_market_spec.json.
Usage: python -m astra_lab.experiments.multi_market select | final"""
from __future__ import annotations
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from astra_lab.baseline import resample
from astra_lab.config import DATA, RESULTS, SEED
from astra_lab.data.multi_market import OUT, UNIVERSE
from astra_lab.experiments import ledger
from astra_lab.experiments.gold_methods import library
from astra_lab.features import indicators as I
from astra_lab.sim.engine import simulate
from astra_lab.stats.metrics import block_bootstrap_mean

FIN, SPLIT, START, HOLD, HORIZON = 0.03, pd.Timestamp("2020-01-01", tz="UTC"), pd.Timestamp("2010-01-01", tz="UTC"), 96, 24
EVENTS = ("S0_random", "S1_keltner", "S2_all_vote", "S3_trend_vote", "S4_keltner_trend", "S5_ml_combo"); REFERENCE = "XAUUSD"


def hourly(name: str) -> pd.DataFrame:
    d = pd.read_parquet(OUT / f"{name}_1h.parquet"); d.index = pd.to_datetime(d.pop("time"), unit="s", utc=True); d = d[~d.index.duplicated()].sort_index().astype(float)
    ok = (d.low > 0) & (d.high >= d[["open", "close"]].max(axis=1)) & (d.low <= d[["open", "close"]].min(axis=1)); d = d[ok]; d["volume"] = 1.0; d["taker_buy_volume"] = 0.5; return d


def daily(h: pd.DataFrame) -> pd.DataFrame:
    x = h.copy(); x.index = x.index + pd.Timedelta(hours=2); x = resample(x, "1D"); return x[x.index.day_of_week < 5]        # +2h: Sunday's opening belongs to Monday


def trend_score(d: pd.DataFrame) -> pd.Series: return pd.Series(np.mean([np.sign(I.roc(d.close.values, n)) for n in (28, 90, 180)], 0), d.index)


def held(sig: np.ndarray, limit=HOLD) -> np.ndarray: return pd.Series(np.where(sig != 0, sig, np.nan)).ffill(limit=limit).fillna(0).values
def crossing(x, k): p = np.r_[0.0, x[:-1]]; return np.where((x >= k) & (p < k), 1, np.where((x <= -k) & (p > -k), -1, 0)).astype(np.int8)


def features(h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """4h bars, votes known at each bar's close, and the rule-based entry signals."""
    x = resample(h, "4h"); lib = {k: v for k, v in library(x).items() if v[0] != "placebo"}; V = pd.DataFrame({k: held(s) for k, (_, s) in lib.items()}, index=x.index)
    ds = trend_score(daily(h)); day = (x.index + pd.Timedelta(hours=2)).floor("1D"); ix = np.searchsorted(ds.index.values, day.values, side="left") - 1      # last day fully finished before this bar's day
    V["daily_trend"] = np.nan_to_num(np.where(ix >= 0, ds.values[np.maximum(ix, 0)], 0.0)); tr = [k for k, (f, _) in lib.items() if f in ("trend", "volatility") and k != "bollinger_reversion"]
    k = lib["keltner_breakout"][1]; sig = {"S1_keltner": k, "S2_all_vote": crossing(V[list(lib)].mean(axis=1).values, 0.3), "S3_trend_vote": crossing(V[tr].mean(axis=1).values, 0.6), "S4_keltner_trend": np.where(k * V.daily_trend.values > 0, k, 0).astype(np.int8)}
    return x, V, sig


def one(a: tuple) -> dict | None:
    name, cut = a; h = hourly(name); h = h[h.index < cut] if cut is not None else h
    if len(h) < 8000: return None
    x, V, sig = features(h); A = I.atr(x.high.values, x.low.values, x.close.values); c = x.close.values; y = np.full(len(c), np.nan); y[:-HORIZON] = np.clip((c[HORIZON:] - c[:-HORIZON]) / A[:-HORIZON], -6, 6)
    end = np.full(len(c), np.datetime64("NaT"), "datetime64[ns]"); end[:-HORIZON] = x.index.values[HORIZON:].astype("datetime64[ns]"); d = daily(h); r = d.close.pct_change(); vol = r.ewm(span=30, min_periods=30).std() * 260 ** .5
    w = (trend_score(d) * (0.10 / vol).clip(upper=3)).fillna(0); p = w.shift(1).fillna(0); cost = UNIVERSE[name][2] / 1e4; s6 = p * r.fillna(0) - p.diff().abs().fillna(0) * cost - p.abs() * FIN / 260
    return {"name": name, "x": x, "V": V, "sig": sig, "dist": 2.5 * A, "y": y, "y_end": end, "s6": s6}


def ml_signals(M: list[dict], last_year: int) -> None:
    """Expanding-window ridge. Year Y is predicted by a model whose training outcomes all ended before Y began. Gold is never trained on."""
    for m in M: m["sig"]["S5_ml_combo"] = np.zeros(len(m["x"]), np.int8)
    for Y in range(2013, last_year + 1):
        t0 = np.datetime64(f"{Y}-01-01"); P, Q = [], []
        for m in M:
            if m["name"] == REFERENCE: continue
            ok = (m["y_end"] < t0) & np.isfinite(m["y"]) & (np.arange(len(m["y"])) >= 300); P.append(m["V"].values[ok]); Q.append(m["y"][ok])
        X, y = np.vstack(P), np.concatenate(Q); mu = X.mean(0); Z = X - mu; b = np.linalg.solve(Z.T @ Z + 100.0 * np.eye(Z.shape[1]), Z.T @ (y - y.mean())); lo, hi = np.quantile(Z @ b, [.05, .95])
        for m in M: q = (m["V"].values - mu) @ b; pq = np.r_[q[0], q[:-1]]; s = np.where((q >= hi) & (pq < hi), 1, np.where((q <= lo) & (pq > lo), -1, 0)); k = m["x"].index.year == Y; m["sig"]["S5_ml_combo"][k] = s[k]


def trades(m: dict, sig, lo, hi) -> pd.DataFrame:
    ix = m["x"].index; t = simulate(m["x"], np.where((ix >= lo) & (ix < hi), sig, 0).astype(np.int8), m["dist"], 1.5, HOLD, UNIVERSE[m["name"]][2] / 1e4)
    if len(t): days = np.asarray((pd.DatetimeIndex(t.exit_time) - pd.DatetimeIndex(t.entry_time)).total_seconds()) / 86400; t["net_r"] = t.net_r - FIN / 365 * days / t.risk_pct; t["market"] = m["name"]
    return t


def test(w: pd.Series, reps=5000) -> dict:
    b = block_bootstrap_mean(w.values, reps, 8); return {"weeks": len(w), "p": float((b <= 0).mean()), "annual": float(w.mean() * 52), "annual_ci": [float(v * 52) for v in np.percentile(b, [2.5, 97.5])], "sharpe": float(w.mean() / w.std() * 52 ** .5)}


def study(stage: str, keep=None) -> dict:
    lo, hi = (START, SPLIT) if stage == "select" else (SPLIT, pd.Timestamp("2027-01-01", tz="UTC"))
    with ProcessPoolExecutor(4) as ex: M = [m for m in ex.map(one, [(n, SPLIT if stage == "select" else None) for n in UNIVERSE]) if m]      # selection never loads later bars
    ml_signals(M, 2019 if stage == "select" else 2026); rng = np.random.default_rng(SEED); out = {"markets": [m["name"] for m in M], "strategies": {}}; weeks = pd.date_range(lo, min(hi, max(m["x"].index[-1] for m in M)), freq="W-SUN", tz="UTC")
    for m in M: rate = (m["sig"]["S1_keltner"] != 0).mean(); m["sig"]["S0_random"] = np.where(rng.random(len(m["x"])) < rate, rng.choice([-1, 1], len(m["x"])), 0).astype(np.int8)
    for s in EVENTS + ("S6_daily_trend",):
        if keep and s not in keep and s != "S0_random": continue
        if s == "S6_daily_trend":
            D = pd.concat({m["name"]: m["s6"][(m["s6"].index >= lo) & (m["s6"].index < hi)] for m in M}, axis=1); per = {k: {"net": float(v.dropna().mean() * 260), "gross": None, "trades": None} for k, v in D.items()}
            P = D.drop(columns=REFERENCE).mean(axis=1).fillna(0); r = test(P.resample("W-SUN").sum()); r["max_drawdown"] = float(((1 + P).cumprod() / (1 + P).cumprod().cummax() - 1).min()); yr = P.groupby(P.index.year).sum()
        else:
            T = pd.concat([trades(m, m["sig"][s], lo, hi) for m in M], ignore_index=True); g = T.groupby("market"); per = {k: {"net": float(v.net_r.mean()), "gross": float(v.gross_r.mean()), "trades": len(v), "total_r": float(v.net_r.sum())} for k, v in g}
            U = T[T.market != REFERENCE]; r = test(U.set_index(pd.DatetimeIndex(U.exit_time)).net_r.resample("W-SUN").sum().reindex(weeks, fill_value=0.0)) | {"trades": len(U), "win_rate": float((U.net_r > 0).mean()), "gross_r": float(U.gross_r.mean()), "net_r": float(U.net_r.mean())}
            eq = U.sort_values("exit_time").net_r.cumsum(); r["max_drawdown_r"] = float((eq - eq.cummax().clip(lower=0)).min()); yr = U.net_r.groupby(pd.DatetimeIndex(U.exit_time).year).sum()
        o = {k: v for k, v in per.items() if k != REFERENCE}; r |= {"markets_positive": f"{sum(v['net'] > 0 for v in o.values())}/{len(o)}", "share_positive": sum(v["net"] > 0 for v in o.values()) / len(o), "by_year": {str(k): float(v) for k, v in yr.items()}, "by_market": per}
        out["strategies"][s] = r; ledger.record("multi_market", stage, {"strategy": s, "markets": len(o)}, {k: v for k, v in r.items() if k not in ("by_market", "by_year")})
    names = [s for s in out["strategies"] if s != "S0_random"]; worst = 0.0
    for i, s in enumerate(sorted(names, key=lambda s: out["strategies"][s]["p"])): worst = max(worst, min(1.0, out["strategies"][s]["p"] * (len(names) - i))); out["strategies"][s]["holm_p"] = worst
    return out


def main(stage: str) -> None:
    sel = RESULTS / "multi_market_select.json"; fin = RESULTS / "multi_market_final.json"
    if (stage == "select" and sel.exists()) or (stage == "final" and fin.exists()): raise SystemExit(f"{stage} was already run; results are frozen")
    keep = json.loads(sel.read_text())["advance"] if stage == "final" else None; o = study(stage, keep); S = o["strategies"]
    if stage == "select":
        a = [s for s in S if s != "S0_random" and S[s]["holm_p"] < 0.10]; o["advance_label"] = "passed selection" if a else "exploratory"; o["advance"] = a or [min((s for s in S if s != "S0_random"), key=lambda s: S[s]["p"])]
    else:
        for s in keep: S[s]["pass"] = bool(S[s]["holm_p"] < 0.05 and S[s]["share_positive"] >= 0.6)
    ledger.save(f"multi_market_{stage}", o); c = ["trades", "win_rate", "gross_r", "net_r", "annual", "annual_ci", "sharpe", "p", "holm_p", "markets_positive", "max_drawdown_r", "max_drawdown", "pass"]
    pd.set_option("display.width", 260); print(len(o["markets"]), "markets"); print(pd.DataFrame(S).T.reindex(columns=c).map(lambda v: np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3) if isinstance(v, float) else v).to_string()); print({k: o[k] for k in ("advance", "advance_label") if k in o})


if __name__ == "__main__": main(sys.argv[1])
