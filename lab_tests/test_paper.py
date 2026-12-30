import re
from pathlib import Path
import numpy as np, pandas as pd, pytest
from astra_lab import baseline as B
from astra_lab.config import ROOT
from astra_lab.paper import live


@pytest.fixture
def obs(tmp_path): return live.Observer(tmp_path / "p.sqlite")
def k(t, o=1, h=2, l=.5, c=1.5, v=1): return [t, o, h, l, c, v, 0, 0, 0, .5]

def test_bar_validation():
    n = 10 * live.BAR; assert live.valid_bar(k(live.BAR), n) is None and live.valid_bar(k(live.BAR + 1), n) == "OFF_GRID_TIMESTAMP" and live.valid_bar(k(n), n) == "BAR_NOT_CLOSED" and live.valid_bar(k(live.BAR, h=1), n) == "INVALID_OHLC"
def test_gap_detection(): assert live.find_gaps([0, live.BAR, 4 * live.BAR]) == [(2 * live.BAR, 3 * live.BAR)]
def test_duplicate_bars_ignored(obs): assert obs.store_bars("BTC", [k(live.BAR), k(live.BAR)], "ws") == 1
def test_paper_start_survives_restart(tmp_path):
    a = live.Observer(tmp_path / "q.sqlite").start; assert live.Observer(tmp_path / "q.sqlite").start == a
def test_reconnects_after_disconnect(obs, monkeypatch):
    n = []; monkeypatch.setattr(obs, "backfill", lambda m: None); monkeypatch.setattr(live.time, "sleep", lambda s: None)
    class W:
        def __init__(s, u, **q): n.append(u)
        def run_forever(s, **q): obs.stop = len(n) >= 3
        def close(s): pass
    monkeypatch.setattr(live.websocket, "WebSocketApp", W); obs.feed("market"); assert len(n) == 3 and obs.reconnects == 2 and "/market/stream" in n[0] and "kline" in n[0] and "depth" not in n[0]
def test_dead_candle_feed_is_not_hidden_by_live_depth(obs, monkeypatch):
    """Regression: the first live session connected, received depth only, and never noticed that candles were missing."""
    t = live.time.time(); obs.last = {(m, r): t - (99 if r == "market" else 0) for m in live.LIVE for r in live.ROUTES}; monkeypatch.setattr(live.time, "sleep", lambda s: setattr(obs, "stop", True)); obs.watchdog(); assert obs.stale == {(m, "market") for m in live.LIVE}
def test_overdue_bar_is_fetched_by_rest(obs, monkeypatch):
    got = []; obs.store_bars("BTC", [k(live.BAR)], "ws"); monkeypatch.setattr(obs, "backfill", got.append); monkeypatch.setattr(live.time, "sleep", lambda s: setattr(obs, "stop", True)); obs.watchdog(); assert got == ["BTC"]
def test_paper_equals_backtest_and_signals_match(obs, bars, tmp_path):
    d = bars.iloc[:4000]; obs.start = 0; obs.store_bars("XAU_PERP", [k(int(t.timestamp() * 1000), r.open, r.high, r.low, r.close, r.volume)[:9] + [r.taker_buy_volume] for t, r in d.iterrows()], "rest"); obs.evaluate("XAU_PERP"); t, c = live.paper_trades(tmp_path / "p.sqlite"); assert c["logged"] == c["recomputed_match"]
    s = B.signals(d).sig.values.copy(); s[:-200] = 0; assert c["logged"] == (s != 0).sum()
def test_no_trading_or_credentials_in_code():
    src = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "astra_lab").rglob("*.py")); assert not re.search(r"/fapi/v\d/order|X-MBX-APIKEY|api_secret|hmac", src)
