"""Multiple-testing control over every methodology x market x timeframe, then freeze candidates BEFORE the holdout is opened."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from astra_lab.config import DATA, MARKETS, config_hash
from astra_lab.experiments import ledger
from astra_lab.stats.metrics import bh_fdr


def main() -> None:
    A = pd.concat([pd.DataFrame(json.loads((DATA / f"methods_{m}_{t}.json").read_text())) for m in ("BTC", "PAXG") for t in ("15min", "1h", "4h")]); key = ["market", "tf", "method", "family"]
    keep = ["trades", "win_rate", "gross_expectancy_r", "cost_r_mean", "expectancy_r", "expectancy_ci", "p_value_gt0", "tstat", "profit_factor", "max_drawdown", "sharpe"]
    d, v = (A[A.stage == s].set_index(key)[keep] for s in ("dev", "val")); T = d.add_suffix("_dev").join(v.add_suffix("_val")).reset_index(); real = ~T.family.isin(["placebo"]) & (T.trades_dev >= 30)
    from scipy.stats import norm
    T["p_t"] = norm.sf(T.tstat_dev.astype(float)); T["fdr_pass"] = False; T.loc[real, "fdr_pass"] = bh_fdr(T.loc[real, "p_t"].fillna(1).values, 0.10)
    n = int(real.sum()); T["bonferroni_pass"] = real & (T.p_t < 0.05 / n); T["candidate"] = T.fdr_pass & (T.expectancy_r_val > 0) & (T.trades_val >= 15)
    pl = T[T.family == "placebo"]; g = T[real].groupby("family")[["gross_expectancy_r_dev", "expectancy_r_dev"]].mean()
    out = {"tests": n, "net_positive_dev": int((T[real].expectancy_r_dev > 0).sum()), "nominal_p05": int((T[real].p_t < .05).sum()), "expected_by_chance_p05": n * .05, "fdr_pass": int(T.fdr_pass.sum()), "bonferroni_pass": int(T.bonferroni_pass.sum()), "candidates": T[T.candidate][key + ["trades_dev", "expectancy_r_dev", "p_t", "expectancy_r_val", "trades_val", "p_value_gt0_val"]].to_dict("records"),
           "dev_val_rank_corr": float(T[real][["gross_expectancy_r_dev", "gross_expectancy_r_val"]].corr("spearman").iloc[0, 1]), "family_mean": g.to_dict("index"), "placebo_mean_gross_dev": float(pl.gross_expectancy_r_dev.mean()), "fib_mean_gross_dev": float(T[T.family == "fibonacci"].gross_expectancy_r_dev.mean()), "fib_placebo_mean_gross_dev": float(pl[pl.method.str.startswith("placebo")].gross_expectancy_r_dev.mean())}
    # Watchlist rule fixed in advance: nominal dev p<0.05 AND positive 2025 AND >=15 validation trades. These are hypotheses, not validated edges.
    W = T[real & (T.p_t < 0.05) & (T.expectancy_r_val > 0) & (T.trades_val >= 15)][["market", "tf", "method"]].to_dict("records")
    spec = {"watchlist": W, "daily_rules": ["buy_hold", "buy_hold_voltarget", "tsmom_ensemble_ls", "tsmom_ensemble_long"], "daily_markets": ["BTC", "PAXG"], "ml": {"markets": ["BTC", "PAXG"], "models": ["ensemble_mean"]}, "volatility": "har", "exit": {"stop_atr": 2.5, "tp_r": 1.5, "max_hold": 96}, "transfer_market": "XAU_PERP"}
    ledger.save("frozen_spec", spec | {"spec_hash": config_hash(spec)}); print("FROZEN", W)
    ledger.save("methods_table", T.sort_values("p_t").to_dict("records")); ledger.save("selection", out); print(json.dumps(ledger.js(out), indent=1, default=str)); print(T.sort_values("p_t").head(12)[["market", "tf", "method", "trades_dev", "gross_expectancy_r_dev", "expectancy_r_dev", "p_t", "expectancy_r_val", "trades_val", "p_value_gt0_val", "fdr_pass"]].round(4).to_string())


if __name__ == "__main__": main()
