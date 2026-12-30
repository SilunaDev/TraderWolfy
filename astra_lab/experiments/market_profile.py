"""How BTC and gold differ: sessions, weekends, US-data hour, proxy tracking. Descriptive only."""
import numpy as np, pandas as pd
from astra_lab.config import DATA
from astra_lab.experiments import ledger


def main() -> None:
    out = {}; D = {k: pd.read_parquet(DATA / f"{k}_15m.parquet") for k in ("BTC", "PAXG", "XAU_PERP")}
    for k, d in D.items():
        r = np.log(d.close).diff().dropna(); v = r ** 2; ny = r.index.tz_convert("America/New_York"); we = r.index.day_of_week >= 5; ann = lambda x: float((x.mean() * 96 * 365) ** .5 * 100); h = r.index.hour; ann830 = (ny.hour == 8) & (ny.minute == 30) & ~we
        day = r.resample("1D").sum(); out[k] = {"annualised_vol_pct": ann(v), "weekday_vol_pct": ann(v[~we]), "weekend_vol_pct": ann(v[we]), "weekend_volume_share_pct": float(100 * d.quote_volume[d.index.day_of_week >= 5].sum() / d.quote_volume.sum()), "vol_by_session_pct": {"Asia 00-07 UTC": ann(v[(h < 7) & ~we]), "Europe 07-13 UTC": ann(v[(h >= 7) & (h < 13) & ~we]), "US 13-21 UTC": ann(v[(h >= 13) & (h < 21) & ~we]), "Late 21-24 UTC": ann(v[(h >= 21) & ~we])},
            "0830_NY_bar_abs_move_vs_average": float(r[ann830].abs().mean() / r[~we].abs().mean()), "daily_kurtosis": float(day.kurt()), "median_quote_volume_per_15m": float(d.quote_volume.median()), "median_atr_pct_15m": float(((d.high - d.low) / d.close).rolling(14).mean().median() * 100)}
    a = pd.concat({k: d.close for k, d in D.items()}, axis=1).dropna(); b = (a.PAXG / a.XAU_PERP - 1) * 1e4; q = np.log(a).diff().dropna(); h4 = np.log(a.resample("4h").last()).diff().dropna()
    out["proxy_check"] = {"paxg_vs_gold_perp_basis_bps_p5_p50_p95": [float(x) for x in np.percentile(b, [5, 50, 95])], "corr_15m": float(q.PAXG.corr(q.XAU_PERP)), "corr_4h": float(h4.PAXG.corr(h4.XAU_PERP)), "btc_gold_corr_4h": float(h4.BTC.corr(h4.XAU_PERP))}
    ledger.save("market_profile", out); import json; print(json.dumps(out, indent=0))


if __name__ == "__main__": main()
