"""Data-quality checks. Missing bars are reported and left missing, never forward-filled."""
from __future__ import annotations
import numpy as np, pandas as pd
from astra_lab.config import DATA, MARKETS, RESULTS

STEP = pd.Timedelta("15min")


def report(df: pd.DataFrame, step: pd.Timedelta = STEP) -> dict:
    ix = df.index; gaps = ix.to_series().diff().dropna(); big = gaps[gaps > step]
    o, h, l, c = (df[k] for k in ("open", "high", "low", "close"))
    ret = np.log(c).diff(); z = ret.abs() / ret.rolling(2000, min_periods=200).std().shift(1)
    return {
        "bars": len(df), "start": str(ix.min()), "end": str(ix.max()), "tz": str(ix.tz),
        "duplicates": int(ix.duplicated().sum()), "monotonic": bool(ix.is_monotonic_increasing),
        "off_grid": int((ix != ix.floor(step)).sum()), "nan_rows": int(df.isna().any(axis=1).sum()),
        "ohlc_violations": int(((h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (l <= 0)).sum()),
        "missing_bars": int((big / step - 1).sum()), "gap_events": len(big), "largest_gap": str(big.max()) if len(big) else "0",
        "zero_volume_bars": int((df["volume"] == 0).sum()), "flat_bars_pct": round(100 * float((h == l).mean()), 3),
        "extreme_moves_gt_20sd": int((z > 20).sum()),
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df.index.duplicated(keep="last")].sort_index().dropna()
    df = df[df.index == df.index.floor(STEP)]
    ok = (df.high >= df[["open", "close"]].max(axis=1)) & (df.low <= df[["open", "close"]].min(axis=1)) & (df.low > 0)
    return df[ok]


def main() -> None:
    import json
    out = {}
    for k in MARKETS:
        raw = pd.read_parquet(DATA / f"{k}_15m_raw.parquet"); out[k] = report(raw)
        c = clean(raw); out[k]["rows_removed"] = len(raw) - len(c); c.to_parquet(DATA / f"{k}_15m.parquet")
        g = c.groupby(c.index.year)
        out[k]["flat_pct_by_year"] = {int(y): round(100 * float((d.high == d.low).mean()), 2) for y, d in g}
    RESULTS.mkdir(exist_ok=True); (RESULTS / "data_quality.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
