# Why ASTRA v1 fails

Baseline: commit `76cb5e8`. The original files are unchanged.

## Your 21 trades

- 7 wins and 14 losses is 33%, but with 21 trades the true rate could be anywhere from 17% to 55%. That sample cannot show whether the system works.
- Your panel says 28 signals but only 21 results. **The other 7 trades were discarded by a bug** (item 1).
- The panel's 25% is 7 / 28. Counting closed trades only gives 33%.
- Your SELL at 3580.58 matches a rebuilt signal at 14:30 UTC on 29 December (3586.63 on the gold perpetual, which also reached its target).
- The closest rebuild gives 28 signals, 8 wins, 12 losses and 8 discarded. It is not exact, because the chart's data feed and start date are unknown. All 28 are reviewed one by one in `lab_results/trade_audit.csv`; counting every trade, the average was -0.09R after costs.

## Indicator problems (`pine/astra_indicator.pine`)

| # | Problem | Effect |
|---|---|---|
| 1 | A new signal overwrites an open trade (line 298) | About 30% of trades never get a result |
| 2 | The signal bar is checked against its own stop | 77 false losses on BTC, 80 on PAXG, 13 on the gold perpetual |
| 3 | Target is checked before stop in the same bar | Flatters results; rare (7 on BTC) |
| 4 | Costs are never used; `i_fric_pct` does nothing | Hides the main cause of losses |
| 5 | The score counts the same trend several times | 95 means "trend indicators agree", not 95% likely |
| 6 | Signals are not limited to closed bars | Arrows can appear and vanish while a bar forms |
| 7 | The "no low volatility" gate is computed but never applied | Low-volatility trades still pass with a score above 85 |
| 8 | Risk %, stop buffer and preset inputs do nothing | Changing them has no effect |
| 9 | Both left-hand panel positions show bottom right | Cosmetic |

The higher-timeframe request itself is correct and does not repaint.

**The score does not rank BTC trades.** Trades scoring 74 to 80 won 45.1% before costs; those above 90 won 38.4%.
**Removing gates barely matters.** The large-candle requirement hurt BTC most: without it, the result before costs improved from +0.01R to +0.08R. It was still negative after costs.

## Strategy script (`pine/astra_strategy.pine`)

It does not test the indicator. Its own comment says "Dummy logic": it uses a different score, a 1.5 ATR stop instead of 2.5, and leaves out most gates. Ignore any Strategy Tester result from it.

## Python engine (`research/`)

| Problem | Evidence |
|---|---|
| ADX is exactly 14 times too large | Median 393 instead of 28, so the RANGE state can never occur |
| Higher-timeframe values use the future | At 10:15 it already returns the 11:00 close |
| The modules are never connected | No code runs the system, and only long setups exist |
| Python and Pine are different systems | Neither can validate the other |
| Costs are not deducted from results | `execution.py`, `baselines.py` |
| Stops are not checked on the entry bar; gaps fill at the stop price | `execution.py` |
| EMA benchmark enters before its signal exists | `baselines.py` |
| Bullish displacement breaks are always labelled MSS; bearish are not | `structure.py` |
| Drawdown, Sharpe and exposure use invalid formulas | `metrics.py` (exposure assumes 20 bars per trade) |
| The holdout lock resets each run | `holdout.py` keeps it in memory only |
| 7 of 40 original tests fail | Tests and code disagree |

These files are kept as evidence. The new code does not use them, except in tests that prove the bugs.
