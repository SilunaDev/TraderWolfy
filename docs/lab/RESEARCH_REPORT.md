# Research report

Data to 29 December 2026. All results are simulated. Nothing here is financial advice or a promise of profit.

## Conclusions

1. **ASTRA v1 has no measurable edge on BTC.** Before costs it wins 40.9% of 1,610 trades (95% range 38.5% to 43.3%). Its 1.5R target needs 40% to break even. After costs it loses 0.15R per trade (95% range -0.21 to -0.09).
2. **No other rule passed.** Of 233 method, market and timeframe combinations, 9 had p < 0.05 in development data. Chance alone would give about 12. None survived multiple-testing correction.
3. **The final test agreed.** Four BTC 4-hour rules were frozen as hypotheses before any of them was run on 2026 data. None was reliably positive in 2026.
4. **Machine learning did not help.** On 2026 data the model ensemble scored AUC 0.506 on BTC and 0.507 on the gold proxy. A coin flip is 0.500.
5. **Volatility is predictable; direction was not.** A simple HAR model beat GARCH, EWMA, yesterday's value and a constant on both markets, including with 2026 added.
6. **One gold result deserves a forward test, not trust.** v1 on the gold perpetual in 2026 made +0.25R per trade before costs on a weekday calendar (167 trades, 95% range +0.07 to +0.43). This check was not planned in advance, covers one year, and did not appear in the 2020 to 2024 gold proxy (-0.04R, 666 trades).

7. **Added later: the gold lead failed on real XAU/USD history.** On 2010 to 2025 prices the unchanged v1 rules lost 0.04R per trade at 1 bps per side (3,076 trades, 95% range -0.09 to -0.003) and were positive in 6 of 16 years. The pass rule was written before the test. Conclusion 6 is therefore most likely one good year.

8. **No other method passed on real gold either**, and the closest one, the 4-hour Keltner breakout, then failed on 30 other markets.
9. **Combining methods did not help.** Votes, a trend filter and a machine-learning mix all lost across 30 markets. See the multi-market test.

## Data

| Dataset | Period | What it is | What it is not |
|---|---|---|---|
| BTC | Jan 2020 to Dec 2026 | Binance BTCUSDT perpetual, 15m | Spot BTC |
| PAXG | Aug 2020 to Dec 2026 | Tokenised gold spot, a long-history proxy | XAU/USD spot, futures or a CFD |
| XAU_PERP | Dec 2025 to Dec 2026 | Binance gold perpetual | XAU/USD spot, COMEX futures or a CFD |

Files are checksum-verified. BTC and XAU_PERP have no missing bars; PAXG has 93. Missing bars are never filled in.
XAU/USD spot history was not available for the main study (Dukascopy answered HTTP 429). It was added afterwards for one confirmatory test only, described below.

## Method

- **Splits:** development to 2024, validation 2025, holdout 2026. Every holdout access is logged in `lab_results/holdout_ledger.json`, and the code refuses a changed specification for the same purpose. It is a safeguard against accidents: someone could still bypass it by giving a new purpose.
- **2026 was not completely untouched:** the audit scored the unmodified v1 on all years, including 2026, about seven minutes before the four rules were frozen. No candidate rule had been run on 2026, and selection used only data to 2025, but I had seen how v1 did that year.
- **Simulator:** entry at the next bar's open. If one bar touches stop and target, it is a stop. Gaps fill at the open. One position at a time.
- **Same exits for every method:** 2.5 ATR stop, 1.5R target, 96-bar time limit. Parameters are textbook values and were not tuned.
- **Statistics:** block-bootstrap intervals, Benjamini-Hochberg correction, deflated Sharpe ratio, Holm correction on the holdout, walk-forward selection, combinatorial overfitting test, Monte Carlo resampling.

### Cost assumptions, per side

| Market | Fee | Half spread | Slippage |
|---|---|---|---|
| BTC | 5.0 bps | 0.1 | 1.0 |
| XAU_PERP | 5.0 bps | 0.2 | 1.0 |
| PAXG | 10.0 bps | 1.0 | 2.0 |

These are assumptions. In the live session the measured half spread was about 0.01 bps on both perpetuals, so the fee dominates. Perpetual funding is included through November 2026; December funding was not yet in the archive and counts as zero.

## BTC and gold behave differently

| | BTC | Gold perpetual | PAXG |
|---|---|---|---|
| Annualised volatility | 63% | 28% | 25% |
| Weekend volatility | 50% | 13% | 24% |
| Weekend share of volume | 18% | 6% | 15% |
| Move in the 08:30 New York bar vs average | 1.3x | 2.0x | 1.7x |

- **Costs hit gold harder.** Gold's 15-minute range is less than half of BTC's, so the same fee takes a larger share of each trade.
- **Weekends:** spot and CFD gold close. Tokens and perpetuals keep trading with little information, which distorts indicators.
- **US data releases** matter more for gold. This matches published work on gold futures (see SOURCES).
- PAXG tracks the gold perpetual well at 4 hours (correlation 0.98), but its price gap ranged from about -66 to +46 bps.

## Methodologies

Average result per trade before costs, development data, all timeframes and both markets:

| Family | Before costs (R) | Evidence in this study |
|---|---|---|
| Derivatives positioning (BTC only) | +0.18 | Few trades; not significant after correction |
| Order flow | +0.02 | Best single lead (BTC 4h); flat in 2026 |
| Fibonacci levels | -0.006 | Same as invented ratios (-0.005) |
| Volatility breakouts | -0.02 | Best 2020 to 2024 rule failed in 2025 |
| Trend indicators | -0.03 | None |
| Smart Money / ICT | -0.03 | None overall; two BTC 4h variants failed the holdout |
| Volume, VWAP, profile | -0.04 | None |
| Structure, support, Wyckoff | -0.05 | None |
| Oscillators | -0.07 | None |
| *Placebos (random entries, invented ratios)* | -0.006 | Reference point |

- **Fibonacci time zones:** turning points were no more common at Fibonacci counts than at other counts (p = 0.38 BTC, 0.71 gold).
- **Elliott Wave:** only a strict, simplified version was tested, and it failed (see the last batch). Wave counting by eye was not tested, because it has no agreed objective rule.
- **Supply and demand zones** are represented by order-block and support/resistance retests, not tested separately.
- **Order book imbalance, spread and depth:** recorded live only. No free long history was available.

### Holdout, 2026

| Rule (BTC 4h) | Trades | Result per trade | 95% range |
|---|---|---|---|
| Donchian 20 | 72 | -0.03R | -0.36 to +0.29 |
| Taker imbalance | 31 | +0.01R | -0.36 to +0.40 |
| CHoCH | 41 | -0.15R | -0.44 to +0.13 |
| MSS | 24 | -0.04R | -0.41 to +0.31 |

These ranges are wide. The rules are unproven, not proven useless.

The same rules on gold, which they were not chosen for:

| Rule (4h) | Gold perpetual | PAXG |
|---|---|---|
| Donchian 20 | -0.14R (-0.42 to +0.13) | -0.09R (-0.41 to +0.27) |
| Taker imbalance | +0.31R (-0.13 to +0.75) | -0.44R (-0.80 to -0.06) |
| CHoCH | +0.10R (-0.19 to +0.39) | -0.14R (-0.51 to +0.23) |
| MSS | +0.02R (-0.35 to +0.39) | -0.14R (-0.58 to +0.26) |

Taker imbalance points in opposite directions on two instruments that track the same metal, which argues against a real gold effect.

**Daily trend ensemble (long/short, volatility-targeted)** returned +14% on BTC and +20% on PAXG in 2026 while holding lost money. Its Sharpe ranges include zero (BTC -1.1 to +2.9; PAXG -0.7 to +3.3), and it lost on PAXG in development. Inconclusive.

## Gold history test, 2010 to 2025

399,965 real XAU/USD 15-minute bars. Rules, costs and the pass mark were fixed first in `lab_results/gold_history_spec.json`; full results are in `lab_results/gold_history.json`.

| Cost per side | Result per trade | Total |
|---|---|---|
| 0 | +0.03R (-0.01 to +0.07) | +90R |
| 0.5 bps | -0.01R (-0.05 to +0.03) | -23R |
| **1 bps (pass mark)** | **-0.04R (-0.09 to -0.003)** | **-135R** |
| 2 bps | -0.12R (-0.16 to -0.08) | -361R |

Random entries averaged -0.01R before costs. The rules are at best marginally better than random, and by less than a normal spread. Worst losing stretch at 1 bps: -183R.

## Gold methods test, 2010 to 2025

Rules were fixed first in `lab_results/gold_methods_spec.json`. 29 price-only methods on three timeframes (87 tests) were run on 2010 to 2019 at 1 bps per side. Methods needing real volume were excluded.

- One test had p < 0.05; chance alone would give about four. None passed the multiple-testing correction.
- The best result of all came from an invented Fibonacci ratio used as a control.
- On 15 minutes, every family lost after costs.

The top three went to the final period, 2020 to 2025, once:

| Finalist | Trades | Net result per trade | Adjusted p | Verdict |
|---|---|---|---|---|
| Keltner breakout, 4h | 288 | +0.15R (-0.01 to +0.30) | 0.068 | Narrow miss |
| Donchian 55, 1h | 775 | +0.02R (-0.06 to +0.11) | 0.60 | Fail |
| HMA slope, 1h | 841 | 0.00R (-0.09 to +0.09) | 0.60 | Fail |

The daily long/short trend rule also missed (Sharpe 0.79, range -0.06 to 1.68). It returned +89%, against +185% for simply holding gold.

**Keltner follow-up (exploratory, decided after seeing the result; `gold_keltner_followup.json`):**

- Positive in all three periods: +0.08R (2010 to 2019), +0.15R (2020 to 2025), +0.41R (2026 gold perpetual, 38 trades, range +0.09 to +0.71).
- Against random entries with the same mix of buys and sells, about 5% did as well in each of the first two periods.
- Most of the profit came from buys. Sells made +0.02R, then lost 0.07R.
- On BTC it lost in 2025. Overnight financing is not included; trades last about 22 four-hour bars.
- The 2026 check was an additional look at holdout data under a new purpose, and is logged as such.
- It trades about once a week, so forward evidence will build slowly.

2020 to 2025 was not fully unseen: the same methods had been run earlier on a gold token covering most of those years.

## Multi-market test, 2010 to 2026

Rules were fixed first in `lab_results/multi_market_spec.json`. Data: 31 OANDA markets, 4-hour bars. Costs include spread and 3% a year financing. Gold is excluded from the totals because the idea came from gold.

| Strategy, 2010 to 2019 | Trades | Before costs | After costs | Markets positive |
|---|---|---|---|---|
| Random entries (control) | 13,454 | +0.013R | -0.069R | 4/30 |
| Keltner breakout | 14,336 | +0.015R | -0.066R | 6/30 |
| All methods voting | 11,019 | 0.000R | -0.082R | 4/30 |
| Trend methods voting | 11,056 | +0.017R | -0.066R | 4/30 |
| Keltner with daily trend filter | 8,961 | +0.012R | -0.070R | 6/30 |
| Machine-learning mix | 3,634 | -0.011R | -0.097R | 4/30 |
| Daily trend portfolio | n/a | -0.8% a year | -3.3% a year | 2/30 |

None passed. The least bad, trend voting, went to 2020 to 2026 once as exploratory: 7,812 trades, -0.059R, 5/30 markets positive. **Fail.** Random entries made -0.068R there.

- Costs are not the only cause: before costs, the results are close to random entries.
- With financing included, Keltner on gold in 2010 to 2019 falls from +0.08R to +0.05R. A real effect would be expected to show in related markets; silver, platinum and copper as a group lost.
- The filtered Keltner looked better on gold in 2010 to 2019 (+0.13R, 296 trades). That is one of many market and strategy pairs, so it is not evidence, and its later years were not opened.
- The financing rate and spreads are assumptions. Commodity and index CFD prices may not match any one broker.

## Last batch: candlesticks, divergence, harmonics, Elliott, Gann HiLo, sessions

Rules were fixed first in `lab_results/last_batch_spec.json`. 21 methods, 93 tests: 57 on gold (15 minutes, 1 hour, 4 hours) and 36 pooled over the 30 other markets (1 hour, 4 hours). Spread and financing included.

- **2010 to 2019:** none of the 93 tests reached p < 0.05; chance alone would give about five. On the 30 other markets every method lost.
- **Final check:** nothing qualified on the other markets. On gold, the inside bar break (4h) went forward as exploratory (p = 0.24).
- **It formally passed on 2020 to 2025:** 261 trades, +0.21R, p = 0.003, 6 of 6 years positive.
- **It then failed the stress test** (`inside_bar_followup.json`, exploratory):
  - Starting the 4-hour candles one, two or three hours later gave -0.02R, +0.04R and -0.04R. A second price source gave -0.09R, +0.02R and -0.03R.
  - On 2026 data it lost: 40 trades, -0.08R (range -0.40 to +0.25).
  - It lost on all 30 other markets in 2010 to 2019, on both timeframes.

Conclusion: the formal pass is reported, but it is not treated as an edge. The locked rules should have included the candle start time check.

Not tested: Gann angles (they depend on chart scaling), wave counting by eye, and news other than an approximate US jobs-report rule.

**Method searching on this data ends here.** Further searches would mostly find luck.

## Models

Logistic regression, top-8 feature selection, Bayesian ridge, random forest, XGBoost, LightGBM, CatBoost, GRU, LSTM, Transformer and an ensemble were trained walk-forward to predict 8-hour direction.

- AUC in 2025 was 0.53 to 0.55 on BTC and 0.51 to 0.53 on PAXG. A one-line rule (bet against the last 24 hours) scored 0.535 on BTC.
- Logistic regression was as good as the complex models. Neural networks added nothing.
- In 2025, three BTC models (logistic, Bayesian ridge, LSTM) had small positive averages after costs. All three ranges include zero. The pre-chosen ensemble lost 14 bps per trade in 2026.
- **Hidden Markov regimes** separated calm from volatile days (p < 0.001) but not up from down days.
- **Anomaly detection** flagged hours followed by moves about 40% larger, with no direction.

## Robustness notes

- The four frozen rules looked strong before the holdout: positive at 3x costs, one bar late, and with 5% of bars missing. They still failed in 2026. Robustness checks do not replace unseen data.
- After adjusting for 233 trials, the best deflated Sharpe probability was 0.55. A common bar is 0.95.
- Choosing each year's best past BTC rule gave +0.12R out of sample from 2022 to 2025 (95% range -0.04 to +0.27), and lost in 2025.
- The overfitting probability came out low (0.07 BTC, 0.001 PAXG). That mostly reflects stable differences in trading cost between rules, not evidence of profit.

## Limitations

- Real XAU/USD history was used for v1 and the price-only methods. Volume-based methods were tested only on gold proxies.
- Textbook parameters only; other settings may differ, but searching them would add more false positives.
- 15-minute bars hide the order of events inside a bar. The simulator assumes the worse case.
- 2026 is now used. Any new idea needs future data, which is what the paper trader collects.
- Machine-learning trades exclude funding.
- `pine/astra_v2_research.pine` compiled in TradingView on 30 December 2026. On FOREX.com XAUUSD 15m (5,000 bars from 30 September 2026) it showed 28 closed trades, 12 wins, +2.0R before costs, +0.9R at 1 bps per side and -3.7R at 5 bps. That is a backtest, and far too few trades to judge.
- **Live paper test, 30 December 2026:** a 35-minute session received all six expected candle closes with no reconnects. It logged one virtual gold short, which matched a later recomputation and was still open at the end. An earlier session that day received no candles because of a connection bug, since fixed. A continuous run followed. This shows the system works, not that a strategy does. Record: `lab_results/live_session.json`.
