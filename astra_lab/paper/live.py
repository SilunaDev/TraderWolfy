"""Read-only live observer + VIRTUAL portfolio. Public market data only: no keys, no order endpoints exist in this code.

Paper trades come from the same simulator as the backtests, replayed over bars recorded since `paper_start`.
Signals are also logged the moment they are first seen, so a later replay can be checked against what was known live.
Run: python -m astra_lab.paper.live --minutes 0   (0 = until Ctrl+C)"""
from __future__ import annotations
import argparse, json, logging, sqlite3, threading, time
from datetime import datetime, timezone
import numpy as np, pandas as pd, requests, websocket
from astra_lab import baseline as B
from astra_lab.config import DATA, MARKETS, VERSION, config_hash
from astra_lab.data import store
from astra_lab.features import indicators as I
from astra_lab.signals.library import build
from astra_lab.sim.engine import simulate

log = logging.getLogger("paper"); REST = "https://fapi.binance.com"; WS = "wss://fstream.binance.com/{}/stream?streams="
# Binance serves klines on /market and order books on /public; the wrong route connects but stays silent.
ROUTES = {"market": "kline_15m", "public": "depth5@500ms"}
DB = DATA / "paper.sqlite"; LIVE = ("BTC", "XAU_PERP"); BAR = 900_000; STALE_S = 30
STRATS = {"astra_v1": ("15min", LIVE), "donchian_20": ("4h", ("BTC",)), "taker_imbalance_z2": ("4h", ("BTC",)), "choch": ("4h", ("BTC",)), "mss": ("4h", ("BTC",))}
SCHEMA = """CREATE TABLE IF NOT EXISTS bars(market TEXT, ts INTEGER, open REAL, high REAL, low REAL, close REAL, volume REAL, taker REAL, source TEXT, PRIMARY KEY(market, ts));
CREATE TABLE IF NOT EXISTS signals(strategy TEXT, market TEXT, bar_ts INTEGER, side INTEGER, close REAL, stop_dist REAL, observed_at TEXT, version TEXT, PRIMARY KEY(strategy, market, bar_ts));
CREATE TABLE IF NOT EXISTS book(market TEXT, minute INTEGER, spread_bps REAL, imbalance REAL, depth_usd REAL, samples INTEGER, PRIMARY KEY(market, minute));
CREATE TABLE IF NOT EXISTS events(at TEXT, level TEXT, kind TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);"""


def now_ms() -> int: return int(time.time() * 1000)
def iso() -> str: return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path=None) -> sqlite3.Connection:
    c = sqlite3.connect(path or DB, timeout=20, check_same_thread=False); c.executescript(SCHEMA); return c


def valid_bar(k: list, now: int) -> str | None:
    """Reason a closed 15m kline must be rejected, or None."""
    t, o, h, l, c, v = int(k[0]), *(float(x) for x in k[1:6])
    if t % BAR: return "OFF_GRID_TIMESTAMP"
    if t + BAR > now + 2000: return "BAR_NOT_CLOSED"
    if not (0 < l <= min(o, c) and h >= max(o, c)) or v < 0: return "INVALID_OHLC"
    return None


def find_gaps(ts: list[int]) -> list[tuple[int, int]]:
    return [(a + BAR, b - BAR) for a, b in zip(ts, ts[1:]) if b - a > BAR]


class Observer:
    def __init__(self, db=None):
        self.db = connect(db); self.lock = threading.RLock(); self.http = requests.Session(); self.last = {}; self.acc = {}; self.stop = False; self.stale = set(); self.reconnects = 0; self.ws = {}
        cur = self.db.execute("SELECT value FROM meta WHERE key='paper_start'").fetchone()
        self.start = int(cur[0]) if cur else now_ms()
        if not cur: self.meta("paper_start", self.start)
        self.meta("config_hash", config_hash({"strategies": STRATS})); self.meta("version", VERSION)

    def meta(self, k, v):
        with self.lock, self.db: self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (k, str(v)))

    def event(self, level, kind, detail=""):
        log.log(getattr(logging, level), "%s %s", kind, detail)
        with self.lock, self.db: self.db.execute("INSERT INTO events VALUES(?,?,?,?)", (iso(), level, kind, str(detail)[:300]))

    def get(self, path, **q):
        for a in range(4):
            try: r = self.http.get(REST + path, params=q, timeout=15); r.raise_for_status(); return r.json()
            except (requests.RequestException, ValueError) as e: self.event("WARNING", "REST_RETRY", f"{path} attempt {a + 1}: {type(e).__name__}"); time.sleep(2 ** a)
        raise ConnectionError(path)

    def store_bars(self, mk, ks, source) -> int:
        n = 0; t = now_ms()
        with self.lock, self.db:
            for k in ks:
                if (why := valid_bar(k, t)): 
                    if why != "BAR_NOT_CLOSED": self.event("ERROR", why, f"{mk} {k[0]}")
                    continue
                n += self.db.execute("INSERT OR IGNORE INTO bars VALUES(?,?,?,?,?,?,?,?,?)", (mk, int(k[0]), *(float(x) for x in k[1:6]), float(k[9]), source)).rowcount
        return n

    def backfill(self, mk):
        """Fill from the last stored bar (or ~200 days for warm-up) to now, then report any remaining gap."""
        r = self.db.execute("SELECT MAX(ts) FROM bars WHERE market=?", (mk,)).fetchone()[0]; s = (r + BAR) if r else now_ms() - 200 * 86_400_000; n = 0
        while s + BAR <= now_ms():
            ks = self.get("/fapi/v1/klines", symbol=MARKETS[mk].symbol, interval="15m", startTime=s, limit=1500)
            if not ks: break
            n += self.store_bars(mk, ks, "rest"); s = int(ks[-1][0]) + BAR
        g = find_gaps([x[0] for x in self.db.execute("SELECT ts FROM bars WHERE market=? ORDER BY ts", (mk,))])
        if g: self.event("ERROR", "DATA_GAP", f"{mk} {len(g)} gaps")
        if n: self.event("INFO", "BACKFILL", f"{mk} +{n} bars"); self.evaluate(mk)

    def frame(self, mk) -> pd.DataFrame:
        d = pd.read_sql("SELECT ts,open,high,low,close,volume,taker AS taker_buy_volume FROM bars WHERE market=? ORDER BY ts", self.db, params=(mk,)); d.index = pd.to_datetime(d.pop("ts"), unit="ms", utc=True); return d

    def evaluate(self, mk):
        """Log signals of the most recent CLOSED bar(s) after paper_start."""
        with self.lock: d = self.frame(mk)
        t0 = pd.Timestamp(self.start, unit="ms", tz="UTC"); closed = pd.Timestamp(now_ms(), unit="ms", tz="UTC")
        for name, (tf, mks) in STRATS.items():
            if mk not in mks: continue
            x, sig, dist = compute(d, name, tf); step = pd.Timedelta(tf); hit = [i for i in range(max(0, len(x) - 200), len(x)) if sig[i] and x.index[i] + step >= t0 and x.index[i] + step <= closed]
            with self.lock, self.db:
                for i in hit:
                    if self.db.execute("INSERT OR IGNORE INTO signals VALUES(?,?,?,?,?,?,?,?)", (name, mk, int(x.index[i].timestamp() * 1000), int(sig[i]), float(x.close.iloc[i]), float(dist[i]), iso(), VERSION)).rowcount: self.event("INFO", "PAPER_SIGNAL", f"{name} {mk} {'LONG' if sig[i] > 0 else 'SHORT'} @ {x.close.iloc[i]}")

    def on_message(self, _, msg):
        m = json.loads(msg); st, d = m["stream"], m["data"]; mk = next(k for k in LIVE if MARKETS[k].symbol.lower() == st.split("@")[0]); self.last[mk, "public" if "depth" in st else "market"] = time.time()
        if "kline" in st:
            k = d["k"]; self.meta(f"price_{mk}", json.dumps({"price": float(k["c"]), "event_ms": d["E"], "latency_ms": now_ms() - d["E"]}))
            if k["x"]:
                if self.store_bars(mk, [[k["t"], k["o"], k["h"], k["l"], k["c"], k["v"], 0, 0, 0, k["V"]]], "ws"): self.event("INFO", "BAR_CLOSED", f"{mk} {pd.Timestamp(k['t'], unit='ms')} close={k['c']}"); threading.Thread(target=self.evaluate, args=(mk,), daemon=True).start()
        elif d["b"] and d["a"]:
            b, a = [(float(p), float(q)) for p, q in d["b"]], [(float(p), float(q)) for p, q in d["a"]]; mid = (b[0][0] + a[0][0]) / 2; vb, va = sum(p * q for p, q in b), sum(p * q for p, q in a); minute = now_ms() // 60_000; A = self.acc.setdefault(mk, [minute, 0, 0, 0, 0])
            if A[0] != minute:
                with self.lock, self.db: self.db.execute("INSERT OR REPLACE INTO book VALUES(?,?,?,?,?,?)", (mk, A[0], A[1] / A[4], A[2] / A[4], A[3] / A[4], A[4]))
                A[:] = [minute, 0, 0, 0, 0]
            A[1] += (a[0][0] - b[0][0]) / mid * 1e4; A[2] += (vb - va) / (vb + va); A[3] += vb + va; A[4] += 1

    def watchdog(self):
        while not self.stop:
            for mk in LIVE:
                for rt in ROUTES:                                       # each feed is judged on its own: one live feed must not hide a dead one
                    k = (mk, rt); age = time.time() - self.last.get(k, time.time())
                    if age > STALE_S and k not in self.stale: self.stale.add(k); self.event("WARNING", "STALE_FEED", f"{mk} {rt} silent {age:.0f}s"); w = self.ws.get(rt); w and w.close()
                    elif age < 5 and k in self.stale: self.stale.discard(k); self.event("INFO", "FEED_RECOVERED", f"{mk} {rt}")
                try:                                                    # safety net: a closed bar the socket never delivered
                    with self.lock: t = self.db.execute("SELECT MAX(ts) FROM bars WHERE market=?", (mk,)).fetchone()[0]
                    if t and now_ms() > t + 2 * BAR + 20_000: self.event("WARNING", "BAR_OVERDUE", f"{mk}: fetching by REST"); self.backfill(mk)
                except ConnectionError as e: self.event("ERROR", "REST_DOWN", e)
            self.meta("heartbeat", now_ms()); self.meta("reconnects", self.reconnects); time.sleep(5)

    def feed(self, rt):
        """Keep one websocket route alive with exponential backoff; heal missed bars after every reconnect."""
        back = 1
        while not self.stop:
            t = time.time(); self.last.update({(k, rt): t for k in LIVE}); url = WS.format(rt) + "/".join(f"{MARKETS[k].symbol.lower()}@{ROUTES[rt]}" for k in LIVE)
            try:
                if rt == "market":
                    for mk in LIVE: self.backfill(mk)
                self.ws[rt] = websocket.WebSocketApp(url, on_open=lambda _: self.event("INFO", "CONNECTED", rt), on_message=self.on_message, on_error=lambda _, e: self.event("WARNING", "WS_ERROR", f"{rt} {e!r}")); self.ws[rt].run_forever(ping_interval=20, ping_timeout=10)
            except ConnectionError as e: self.event("ERROR", "REST_DOWN", e)
            back = 1 if time.time() - t > 60 else min(back * 2, 60)
            if not self.stop: self.reconnects += 1; self.event("WARNING", "RECONNECT", f"{rt} in {back}s"); time.sleep(back)

    def run(self, minutes=0.0):
        skew = self.get("/fapi/v1/time")["serverTime"] - now_ms(); self.meta("clock_skew_ms", skew); self.event("WARNING" if abs(skew) > 2000 else "INFO", "CLOCK_SKEW", f"{skew} ms"); end = time.time() + minutes * 60 if minutes else float("inf")
        T = [threading.Thread(target=self.watchdog, daemon=True)] + [threading.Thread(target=self.feed, args=(rt,), daemon=True) for rt in ROUTES]
        for t in T: t.start()
        try:
            while time.time() < end and not self.stop: time.sleep(0.5)
        finally:
            self.stop = True
            for w in self.ws.values(): w.close()
            for t in T: t.join(timeout=8)
            self.event("INFO", "STOPPED")


def compute(d15, name, tf):
    x = d15 if tf == "15min" else B.resample(d15, tf); x = x if tf == "15min" else x[x.index + pd.Timedelta(tf) <= d15.index[-1] + pd.Timedelta("15min")]     # drop an unfinished 4h bar
    if name == "astra_v1": s = B.signals(x); return x, s.sig.values, s.stop_dist.values
    return x, build(x)[name][1], 2.5 * I.atr(x.high.values, x.low.values, x.close.values)


def paper_trades(db=None) -> tuple[pd.DataFrame, dict]:
    """Forward trades = recorded signals replayed through the shared simulator. Also cross-checks logged vs recomputed signals."""
    c = connect(db); o = object.__new__(Observer); o.db = c; g = pd.read_sql("SELECT * FROM signals", c); out = []; chk = {"logged": len(g), "recomputed_match": 0}
    for (n, mk), z in g.groupby(["strategy", "market"]):
        x, sig, dist = compute(o.frame(mk), n, STRATS[n][0]); ix = x.index.get_indexer(pd.to_datetime(z.bar_ts, unit="ms", utc=True)); s = np.zeros(len(x), np.int8); ok = ix >= 0; s[ix[ok]] = z.side.values[ok]; chk["recomputed_match"] += int((sig[ix[ok]] == z.side.values[ok]).sum())
        t = simulate(x, s, dist, 1.5, 96, store.cost(mk)); t["strategy"], t["market"] = n, mk; out.append(t)
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), chk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--minutes", type=float, default=0); a = ap.parse_args(); logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); DATA.mkdir(exist_ok=True)
    try: Observer().run(a.minutes)
    except KeyboardInterrupt: pass
