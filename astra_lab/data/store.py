"""Dataset access with a persistent holdout seal. DEV: to 2024, VAL: 2025, HOLDOUT: 2026."""
from __future__ import annotations
import json
from datetime import datetime, timezone
import pandas as pd
from astra_lab.config import DATA, MARKETS, RESULTS

DEV_END, VAL_END = pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC")
SEAL = RESULTS / "holdout_ledger.json"


def _seal(purpose: str, spec_hash: str) -> None:
    """Every holdout look is logged forever. A second look for the same purpose with a different spec is refused."""
    log = json.loads(SEAL.read_text()) if SEAL.exists() else []
    if any(e["purpose"] == purpose and e["spec_hash"] != spec_hash for e in log):
        raise RuntimeError(f"HOLDOUT ALREADY USED for '{purpose}' with a different specification")
    log.append({"purpose": purpose, "spec_hash": spec_hash, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    RESULTS.mkdir(exist_ok=True); SEAL.write_text(json.dumps(log, indent=1))


def load(market: str, stage: str = "dev", purpose: str = "", spec_hash: str = "") -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"{market}_15m.parquet")
    if stage == "dev": return df[df.index < DEV_END]
    if stage == "val": return df[df.index < VAL_END]
    if stage != "holdout": raise ValueError(stage)
    if not (purpose and spec_hash): raise PermissionError("holdout access needs purpose and spec_hash")
    _seal(purpose, spec_hash); return df


def funding(market: str) -> pd.DataFrame | None:
    p = DATA / f"{market}_funding.parquet"
    return pd.read_parquet(p) if MARKETS[market].funding and p.exists() else None


def cost(market: str, mult: float = 1.0) -> float: return MARKETS[market].cost_per_side * mult
