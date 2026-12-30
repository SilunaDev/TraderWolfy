"""Hourly bars for a fixed list of liquid markets (personal research only; files are not redistributed).
Source: https://huggingface.co/bunqi OANDA_* datasets, hourly folder. Run: python -m astra_lab.data.multi_market [NAME ...]"""
from __future__ import annotations
import io, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
from astra_lab.config import DATA

OUT = DATA / "multi"; API = "https://huggingface.co/api/datasets/bunqi/{}/tree/main/60"; URL = "https://huggingface.co/datasets/bunqi/{}/resolve/main/{}"
# name: (dataset, class, assumed all-in cost per side in basis points: half spread + slippage at a retail CFD broker). Fixed before any test.
UNIVERSE = {"XAUUSD": ("OANDA_XAUUSD_Gold", "metal", 1.0), "XAGUSD": ("OANDA_XAGUSD_Silver", "metal", 4.0), "XPTUSD": ("OANDA_XPTUSD_Platinum", "metal", 6.0), "COPPER": ("OANDA_XCUUSD_Copper", "metal", 4.0),
            "WTI": ("OANDA_WTICOUSD_West-Texas-Oil", "energy", 3.0), "BRENT": ("OANDA_BCOUSD_Brent-Crude-Oil", "energy", 3.0), "NATGAS": ("OANDA_NATGASUSD_Natural-Gas", "energy", 10.0),
            "SPX500": ("OANDA_SPX500USD_US-SPX-500", "index", 1.5), "NAS100": ("OANDA_NAS100USD_US-Nas-100", "index", 1.5), "GER": ("OANDA_DE30EUR_Germany-30", "index", 1.5), "UK100": ("OANDA_UK100GBP_UK-100", "index", 2.0),
            "JP225": ("OANDA_JP225USD_Japan-225", "index", 2.5), "HK33": ("OANDA_HK33HKD_Hong-Kong-33", "index", 3.0), "AU200": ("OANDA_AU200AUD_Australia-200", "index", 2.5),
            "US10Y": ("OANDA_USB10YUSD_US-10Y-T-Note", "bond", 1.5), "US30Y": ("OANDA_USB30YUSD_US-T-Bond", "bond", 2.0), "BUND": ("OANDA_DE10YBEUR_Bund", "bond", 1.5),
            "CORN": ("OANDA_CORNUSD_Corn", "grain", 8.0), "WHEAT": ("OANDA_WHEATUSD_Wheat", "grain", 8.0), "SOYBEAN": ("OANDA_SOYBNUSD_Soybeans", "grain", 6.0),
            **{k: (f"OANDA_{k}_{k}", "fx", c) for k, c in dict(EURUSD=1.0, GBPUSD=1.0, USDJPY=1.0, AUDUSD=1.2, NZDUSD=1.5, USDCAD=1.2, USDCHF=1.2, EURJPY=1.3, GBPJPY=1.6, EURGBP=1.3, AUDJPY=1.5).items()}}
_gate, _next = threading.Lock(), [0.0]


def _get(s: requests.Session, url: str) -> requests.Response:
    for a in range(6):
        with _gate: w = max(0.0, _next[0] - time.time()); _next[0] = max(time.time(), _next[0]) + 0.09       # about 11 requests a second in total
        time.sleep(w); r = s.get(url, timeout=60)
        if r.status_code == 429 or r.status_code >= 500: time.sleep(min(120, int(r.headers.get("Retry-After", 0) or 5 * 2 ** a))); continue
        r.raise_for_status(); return r
    raise ConnectionError(url)


def fetch(name: str) -> str:
    f = OUT / f"{name}_1h.parquet"
    if f.exists(): return f"{name} cached"
    ds = UNIVERSE[name][0]; s = requests.Session(); s.headers["User-Agent"] = "research-script"; files, url = [], API.format(ds) + "?limit=1000"
    while url: r = _get(s, url); files += r.json(); url = r.links.get("next", {}).get("url")
    paths = [x["path"] for x in files if x["path"].endswith(".parquet") and x["path"][-18:-14] >= "2008" and x["size"] > 0]
    with ThreadPoolExecutor(4) as ex: parts = list(ex.map(lambda p: pd.read_parquet(io.BytesIO(_get(s, URL.format(ds, p)).content)), paths))
    d = pd.concat([p for p in parts if len(p)]); OUT.mkdir(exist_ok=True); d.to_parquet(f); return f"{name} files={len(paths)} rows={len(d)} cols={list(d.columns)}"


if __name__ == "__main__":
    for n in sys.argv[1:] or UNIVERSE: print(fetch(n), flush=True)
