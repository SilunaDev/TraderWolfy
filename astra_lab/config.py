"""Central configuration. Changing anything here changes `config_hash()` and is recorded per experiment."""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"            # git-ignored; rebuilt by `python -m astra_lab.data.collect`
RESULTS = ROOT / "lab_results"  # small JSON/CSV evidence, meant to be committed
VERSION = "2.0.0-research"
SEED = 20261230


@dataclass(frozen=True)
class Market:
    key: str
    symbol: str
    venue: str              # "spot" or "um" (USD-margined perpetual)
    start: str              # first month YYYY-MM
    description: str
    fee_bps: float          # per side, taker
    half_spread_bps: float  # per side
    slippage_bps: float     # per side
    funding: bool

    @property
    def cost_per_side(self) -> float:
        return (self.fee_bps + self.half_spread_bps + self.slippage_bps) / 1e4


# Costs are ASSUMPTIONS (documented in docs/lab/RESEARCH_REPORT.md), stress-tested at 0x/1x/2x.
MARKETS = {
    "BTC": Market("BTC", "BTCUSDT", "um", "2020-01", "Binance BTCUSDT USD-M perpetual", 5.0, 0.1, 1.0, True),
    "XAU_PERP": Market("XAU_PERP", "XAUUSDT", "um", "2025-12", "Binance XAUUSDT gold perpetual (derivative, NOT spot XAU/USD)", 5.0, 0.2, 1.0, True),
    "PAXG": Market("PAXG", "PAXGUSDT", "spot", "2020-08", "PAX Gold token spot (long-history gold PROXY, NOT spot XAU/USD)", 10.0, 1.0, 2.0, False),
}


def config_hash(extra: dict | None = None) -> str:
    blob = {"version": VERSION, "seed": SEED, "markets": {k: asdict(v) for k, v in MARKETS.items()}, "extra": extra or {}}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode()).hexdigest()[:12]
