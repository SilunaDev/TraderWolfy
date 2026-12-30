"""Download public Binance archive files (no API key). Read-only, resumable, checksum-verified."""
from __future__ import annotations
import argparse, hashlib, io, logging, zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import pandas as pd, requests
from astra_lab.config import DATA, MARKETS, Market

log = logging.getLogger(__name__)
BASE = "https://data.binance.vision/data"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote", "ignore"]


def months(start: str, end: str) -> list[str]:
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def to_utc(raw: pd.Series) -> pd.DatetimeIndex:
    """Archive timestamps are ms, but SPOT files switched to microseconds in 2025. Detect per value."""
    v = pd.to_numeric(raw).astype("int64")
    ms = v.where(v < 10**14, v // 1000)
    return pd.DatetimeIndex(pd.to_datetime(ms, unit="ms", utc=True))


def fetch(session: requests.Session, url: str) -> bytes | None:
    """Return verified bytes, None if the archive has no such file. Any other failure raises."""
    r = session.get(url, timeout=60)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    c = session.get(url + ".CHECKSUM", timeout=60)
    c.raise_for_status()
    if hashlib.sha256(r.content).hexdigest() != c.text.split()[0]:
        raise IOError(f"checksum mismatch: {url}")
    return r.content


def read_zip(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(z.namelist()[0]).decode()
    has_header = not raw[:1].isdigit()
    return pd.read_csv(io.StringIO(raw), header=0 if has_header else None)


def klines(m: Market, interval: str = "15m", workers: int = 8) -> pd.DataFrame:
    root = "spot" if m.venue == "spot" else "futures/um"
    now = datetime.now(timezone.utc)
    last_full = (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    urls = [f"{BASE}/{root}/monthly/klines/{m.symbol}/{interval}/{m.symbol}-{interval}-{x}.zip" for x in months(m.start, last_full)]
    urls += [f"{BASE}/{root}/daily/klines/{m.symbol}/{interval}/{m.symbol}-{interval}-{now:%Y-%m}-{d:02d}.zip" for d in range(1, now.day)]
    with requests.Session() as s, ThreadPoolExecutor(workers) as ex:
        blobs = list(ex.map(lambda u: fetch(s, u), urls))
    missing = [u.rsplit("/", 1)[1] for u, b in zip(urls, blobs) if b is None]
    if missing:
        log.warning("%s: %d archive files absent: %s", m.key, len(missing), missing[:5])
    parts = []
    for b in blobs:
        if b is not None:
            d = read_zip(b); d.columns = COLS; parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df.index = to_utc(df.pop("open_time")); df.index.name = "ts"
    return df[["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_volume"]].astype(float)


def funding(m: Market, workers: int = 8) -> pd.DataFrame:
    last_full = (datetime.now(timezone.utc).replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    urls = [f"{BASE}/futures/um/monthly/fundingRate/{m.symbol}/{m.symbol}-fundingRate-{x}.zip" for x in months(m.start, last_full)]
    with requests.Session() as s, ThreadPoolExecutor(workers) as ex:
        blobs = [b for b in ex.map(lambda u: fetch(s, u), urls) if b is not None]
    d = pd.concat([read_zip(b) for b in blobs], ignore_index=True)
    d.columns = ["ts", "interval_h", "rate"]
    d.index = to_utc(d.pop("ts")).floor("1min")
    return d.astype(float).sort_index()


def open_interest(symbol: str = "BTCUSDT", start: str = "2021-12-01", workers: int = 16) -> pd.DataFrame:
    days = pd.date_range(start, datetime.now(timezone.utc).date() - timedelta(days=1), freq="D")
    urls = [f"{BASE}/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{d:%Y-%m-%d}.zip" for d in days]
    with requests.Session() as s:
        s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=workers))
        with ThreadPoolExecutor(workers) as ex:
            blobs = [b for b in ex.map(lambda u: fetch(s, u), urls) if b is not None]
    d = pd.concat([read_zip(b) for b in blobs], ignore_index=True)
    d.index = pd.to_datetime(d["create_time"], utc=True)
    return d[["sum_open_interest"]].astype(float).sort_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--markets", nargs="*", default=list(MARKETS))
    ap.add_argument("--oi", action="store_true", help="also fetch BTC open interest (about 1,850 small files)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    DATA.mkdir(exist_ok=True)
    for k in a.markets:
        m = MARKETS[k]
        df = klines(m); df.to_parquet(DATA / f"{k}_15m_raw.parquet")
        print(k, len(df), df.index.min(), df.index.max(), flush=True)
        if m.funding:
            f = funding(m); f.to_parquet(DATA / f"{k}_funding.parquet"); print(k, "funding", len(f), f.index.max(), flush=True)
    if a.oi:
        o = open_interest(); o.to_parquet(DATA / "BTC_oi.parquet"); print("OI", len(o), o.index.min(), o.index.max())


if __name__ == "__main__":
    main()
