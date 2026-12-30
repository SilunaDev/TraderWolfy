"""Local research dashboard (read-only, binds to 127.0.0.1). Run: python -m astra_lab.report.server --port 8765"""
from __future__ import annotations
import argparse, json, threading, time, traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import numpy as np, pandas as pd
from astra_lab import baseline as B
from astra_lab.config import MARKETS, RESULTS, VERSION
from astra_lab.experiments.ledger import js
from astra_lab.features import indicators as I
from astra_lab.paper import live
from astra_lab.stats.metrics import summarize

STATIC = Path(__file__).parent / "static"; _cache: dict = {}; _lock = threading.Lock()


def cached(key, ttl, fn):
    with _lock:
        t, v = _cache.get(key, (0, None))
        if time.time() - t > ttl: v = fn(); _cache[key] = (time.time(), v)
        return v


def research() -> dict:
    out = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in RESULTS.glob("*.json")}; a = RESULTS / "trade_audit.csv"
    if a.exists(): out["trade_audit"] = pd.read_csv(a).to_dict("records")
    H = []
    for p in RESULTS.glob("ledger_*.jsonl"):
        for ln in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(ln); q = r["result"]; H.append({"at": r["at"], "experiment": r["experiment"], "stage": r["stage"], "hash": r["config_hash"], "config": " ".join(str(v) for v in r["config"].values()), "n": q.get("trades", q.get("days", q.get("n"))), "metric": next((f"{k} {q[k]:.4f}" for k in ("expectancy_r", "sharpe", "auc", "deflated_sharpe_prob") if q.get(k) is not None), ""), "verdict": q.get("verdict", "")})
    out["history"] = sorted(H, key=lambda r: r["at"], reverse=True); out["version"] = VERSION; return out


def har_forecast(d: pd.DataFrame) -> dict:
    """Next-24h volatility from HAR on trailing 24h blocks, with an 80% error band from its own residuals."""
    r = np.log(d.close).diff().dropna() ** 2 * 1e4; k = len(r) // 96; rv = np.maximum(r.values[-k * 96:].reshape(k, 96).sum(1), 1e-3); y = pd.Series(np.log(rv)); X = pd.DataFrame({"c": 1.0, "d": y, "w": pd.Series(rv).rolling(7).mean().map(np.log), "m": pd.Series(rv).rolling(30).mean().map(np.log)}); A = X.shift(1).dropna()
    b, *_ = np.linalg.lstsq(A.values, y[A.index].values, rcond=None); e = y[A.index].values - A.values @ b; f = float(X.iloc[-1].values @ b); pc = lambda z: float(np.exp(z / 2)); return {"forecast_24h_pct": pc(f + e.var() / 2), "low": pc(f - 1.28 * e.std()), "high": pc(f + 1.28 * e.std()), "last_24h_pct": pc(y.iloc[-1]), "percentile": float((y < f).mean() * 100)}


def state() -> dict:
    if not live.DB.exists(): return {"available": False}
    c = live.connect(); m = dict(c.execute("SELECT * FROM meta")); hb = int(m.get("heartbeat", 0)); out = {"available": True, "running": time.time() * 1000 - hb < 20_000, "meta": m, "markets": {}, "events": [dict(zip(("at", "level", "kind", "detail"), r)) for r in c.execute("SELECT * FROM events ORDER BY rowid DESC LIMIT 60")]}
    o = object.__new__(live.Observer); o.db = c
    for mk in live.LIVE:
        d = o.frame(mk)
        if len(d) < 1000: continue
        s = B.signals(d).iloc[-1]; age = (pd.Timestamp.now("UTC") - d.index[-1]).total_seconds() / 60 - 15; bk = c.execute("SELECT AVG(spread_bps),AVG(imbalance),AVG(depth_usd),SUM(samples),COUNT(*) FROM book WHERE market=?", (mk,)).fetchone(); px = json.loads(m.get(f"price_{mk}", "{}"))
        out["markets"][mk] = {"description": MARKETS[mk].description, "price": px.get("price"), "price_ms": px.get("event_ms"), "latency_ms": px.get("latency_ms"), "bars": len(d), "gaps": len(live.find_gaps([int(t.timestamp() * 1000) for t in d.index])), "last_bar": str(d.index[-1]), "bar_overdue_min": round(max(0, age - 15), 1), "trend_regime": "BULL" if s.trend >= .4 else "BEAR" if s.trend <= -.4 else "RANGE" if abs(s.trend) < .2 else "TRANSITION", "trend_score": s.trend, "adx": s.adx, "rsi": s.rsi, "vol_percentile": s.volp, "v1_bull": s.q_bull, "v1_bear": s.q_bear, "volatility": har_forecast(d),
                              "book": dict(zip(("spread_bps", "imbalance", "depth_usd", "samples", "minutes"), bk)), "assumed_half_spread_bps": MARKETS[mk].half_spread_bps}
    t, chk = live.paper_trades(); start = pd.Timestamp(int(m["paper_start"]), unit="ms", tz="UTC"); hrs = (pd.Timestamp.now("UTC") - start).total_seconds() / 3600
    out["paper"] = {"start": str(start), "hours": hrs, "signal_check": chk, "summary": {}, "trades": []}
    if len(t):
        for n, g in t.groupby("strategy"): done = g[g.reason != "END_OF_DATA"]; out["paper"]["summary"][n] = summarize(done) | {"open": int((g.reason == "END_OF_DATA").sum())}
        out["paper"]["trades"] = t.astype({"signal_time": str, "entry_time": str, "exit_time": str})[["strategy", "market", "side", "signal_time", "entry", "stop", "target", "exit", "reason", "net_r"]].tail(100).to_dict("records")
    g = pd.read_sql("SELECT * FROM signals ORDER BY bar_ts DESC LIMIT 50", c); out["paper"]["signals"] = g.to_dict("records"); return out


def candles(mk: str) -> dict:
    if mk not in live.LIVE: raise KeyError(mk)
    c = live.connect(); o = object.__new__(live.Observer); o.db = c; d = o.frame(mk); s = B.signals(d); k = slice(-700, None); T = (d.index[k].asi8 // (10**9 if d.index.unit == "ns" else 10**3 if d.index.unit == "ms" else 10**6 if d.index.unit == "us" else 1)).tolist(); ln = lambda v: [{"time": t, "value": float(x)} for t, x in zip(T, v[k]) if np.isfinite(x)]; cl = d.close.values; vw = I.grouped_vwap((d.high.values + d.low.values + cl) / 3, d.volume.values, d.index.floor("D").asi8)
    return {"candles": [dict(time=t, open=a, high=b, low=e, close=f) for t, a, b, e, f in zip(T, *(d[x].values[k].tolist() for x in ("open", "high", "low", "close")))], "ema50": ln(I.ema(cl, 50)), "ema200": ln(I.ema(cl, 200)), "vwap": ln(vw), "signals": [{"time": t, "side": int(x)} for t, x in zip(T, s.sig.values[k]) if x]}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=str(STATIC), **k)
    def log_message(self, *a): pass
    def end_headers(self): self.send_header("Cache-Control", "no-store"); super().end_headers()
    def do_GET(self):
        u = urlparse(self.path); R = {"/api/research": lambda: cached("r", 60, research), "/api/state": lambda: cached("s", 8, state), "/api/candles": lambda: cached("c" + (q := parse_qs(u.query).get("market", ["BTC"])[0]), 20, lambda: candles(q))}
        if u.path not in R: return super().do_GET()
        try: code, body = 200, R[u.path]()
        except Exception as e: traceback.print_exc(); code, body = 500, {"error": type(e).__name__}
        b = json.dumps(js(body), default=str).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); a = ap.parse_args(); print(f"http://127.0.0.1:{a.port}", flush=True); ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
