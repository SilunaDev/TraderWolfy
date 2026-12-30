# Sources

Repository details were read from the GitHub API on 30 December 2026. No code was copied from any of them. "Used" means installed as a library.

## Repositories

| Project | Licence | Last push | Use and limits |
|---|---|---|---|
| [freqtrade](https://github.com/freqtrade/freqtrade) | GPL-3.0 | 2026-12-29 | Crypto bot with backtesting and look-ahead checks. Copyleft. Reference only |
| [hummingbot](https://github.com/hummingbot/hummingbot) | Apache-2.0 | 2026-12-24 | Market making; needs order-book data |
| [QuantConnect LEAN](https://github.com/QuantConnect/Lean) | Apache-2.0 | 2026-12-30 | Full multi-asset engine; heavy for this project |
| [backtrader](https://github.com/mementum/backtrader) | GPL-3.0 | 2024-08-19 | Little recent activity |
| [vectorbt](https://github.com/polakowo/vectorbt) | Commons Clause | 2026-12-28 | Fast sweeps; the licence restricts selling, so it is not open source in the usual sense |
| [TA-Lib Python](https://github.com/TA-Lib/ta-lib-python) | BSD-2-Clause | 2026-12-30 | Indicators; needs a native library |
| pandas-ta | Unclear | Repository not found | The original GitHub repository is gone. A [community fork](https://github.com/xgboosted/pandas-ta-classic) is MIT |
| [FinRL](https://github.com/AI4Finance-Foundation/FinRL) | MIT | 2026-12-30 | Reinforcement learning; easy to overfit |
| [Qlib](https://github.com/microsoft/qlib) | MIT | 2026-12-09 | Machine-learning platform centred on equities |
| [Backtesting.py](https://github.com/kernc/backtesting.py) | AGPL-3.0 | 2026-08-05 | Simple; strong copyleft |
| [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) | LGPL-3.0 | 2026-12-30 | Event-driven; a good next step if order-book simulation is needed |
| [smart-money-concepts](https://github.com/joshyattridge/smart-money-concepts) | MIT | 2026-04-03 | ICT definitions |
| [hftbacktest](https://github.com/nkaz001/hftbacktest) | MIT | 2025-12-23 | Queue-aware order-book simulation |
| [jesse](https://github.com/jesse-ai/jesse) | MIT | 2026-12-29 | Crypto strategy framework |
| [ccxt](https://github.com/ccxt/ccxt) | MIT | 2026-12-30 | Exchange connector |
| [mlfinlab](https://github.com/hudson-and-thames/mlfinlab) | Proprietary terms | 2023-10-02 | Not usable without a licence |
| [pypbo](https://github.com/esvhd/pypbo) | AGPL-3.0 | 2026-07-06 | Overfitting probability; reimplemented here from the paper |
| [ML for Trading](https://github.com/stefan-jansen/machine-learning-for-trading) | MIT | 2026-12-30 | Teaching material |
| [arch](https://github.com/bashtage/arch) | NCSA | 2026-12-30 | **Used** for GARCH |
| [hmmlearn](https://github.com/hmmlearn/hmmlearn) | BSD-3-Clause | 2024-10-31 | **Used** for regimes |
| [lightweight-charts](https://github.com/tradingview/lightweight-charts) | Apache-2.0 | 2026-12-18 | **Used**, version 5.0.8, with its logo and notice kept |
| [binance-public-data](https://github.com/binance/binance-public-data) | None stated | 2026-12-21 | **Used** as the data source |

Why a small custom simulator: the project needed one engine shared by backtest and paper trading, with permissive licensing and rules simple enough to test line by line.

## Gold history

[XAUUSD 2009 to 2026](https://huggingface.co/datasets/vichetkao/xauusd_dataset_2026) by Kao Vichet, built from HistData.com and [Pcitycrypto/xauusd](https://huggingface.co/datasets/Pcitycrypto/xauusd) (CC BY 4.0). HistData has its own terms, so the file is not redistributed here.

## Papers

Bibliographic details were confirmed through Crossref. The notes on papers marked * come from general knowledge of the work; the full texts were not re-read for this project.

| Paper | Relevance |
|---|---|
| [Brock, Lakonishok, LeBaron 1992](https://doi.org/10.1111/j.1540-6261.1992.tb04681.x) * | Early support for simple trading rules |
| [Sullivan, Timmermann, White 1999](https://doi.org/10.1111/0022-1082.00163) * | Re-tests such rules allowing for data snooping |
| [Lo, Mamaysky, Wang 2000](https://doi.org/10.1111/0022-1082.00265) * | Statistical treatment of chart patterns |
| [Park, Irwin 2007](https://doi.org/10.1111/j.1467-6419.2007.00519.x) * | Review of technical-analysis profitability studies |
| [White 2000](https://doi.org/10.1111/1468-0262.00152), [Hansen 2005](https://doi.org/10.1198/073500105000000063) * | Tests for data snooping |
| [Harvey, Liu, Zhu 2015](https://doi.org/10.1093/rfs/hhv059) * | Why many published factors are likely false |
| [Bailey, López de Prado 2014](https://doi.org/10.3905/jpm.2014.40.5.094) * | Deflated Sharpe ratio, used here |
| [Bailey et al. 2016](https://doi.org/10.21314/JCF.2016.322) * | Probability of backtest overfitting, used here |
| [Politis, Romano 1994](https://doi.org/10.1080/01621459.1994.10476870) * | Block-style bootstrap |
| [Moskowitz, Ooi, Pedersen 2012](https://doi.org/10.1016/j.jfineco.2011.11.003) * | Time-series momentum; basis of the daily trend rules |
| [Hudson, Urquhart 2019](https://doi.org/10.1007/s10479-019-03357-1) * | Technical rules in cryptocurrency |
| [Shen, Urquhart, Wang 2021](https://doi.org/10.1111/fire.12290) * | Bitcoin intraday momentum |
| [Liu, Tsyvinski 2020](https://doi.org/10.1093/rfs/hhaa113) * | Cryptocurrency risk and return |
| [Bollerslev 1986](https://doi.org/10.1016/0304-4076(86)90063-1), [Corsi 2008](https://doi.org/10.1093/jjfinec/nbp001) * | GARCH and HAR volatility models |
| [Cont, Kukanov, Stoikov 2013](https://doi.org/10.1093/jjfinec/nbt003) * | Order-flow imbalance and price impact |
| [Gu, Kelly, Xiu 2020](https://doi.org/10.1093/rfs/hhaa009) * | Machine learning for asset pricing |
| [Grinsztajn et al. 2022](https://doi.org/10.52202/068431-0037), [Zeng et al. 2023](https://doi.org/10.1609/aaai.v37i9.26317) * | Trees vs deep learning; doubts about Transformers for forecasting |
| [Baur, Lucey 2010](https://doi.org/10.1111/j.1540-6288.2010.00244.x) * | Gold as hedge and safe haven |
| [Hauptfleisch, Putniņš, Lucey 2016](https://doi.org/10.1002/fut.21775) | London spot and New York futures both set the price; New York leads on average (working-paper summary) |
| [Sobti, Sehgal, Ilango 2021](https://doi.org/10.1016/j.irfa.2021.101893) | News surprises and gold price discovery (title and record only) |
| [Tsinaslanidis, Guijarro, Voukelatos 2022](https://doi.org/10.1016/j.eswa.2021.115893) | Fibonacci zones; reported by a secondary source as no better than random zones |
| [Jaquart, Dann, Weinhardt 2021](https://doi.org/10.1016/j.jfds.2021.03.001) | Short-term Bitcoin prediction; gains vanished after costs (search summary) |

## Weaker evidence

- No peer-reviewed study of SMC order blocks or fair value gaps was found.
- [Order Block Statistics](https://www.tradingview.com/script/yFmy3VBi-Order-Block-OB-Statistics-Real-Win-Rate-vs-Random-Levels/) and [SMC rules on four years of gold](https://www.mql5.com/en/blogs/post/785104) are practitioner tests that report no edge. Neither is peer reviewed.
- Pine behaviour: [TradingView on repainting](https://www.tradingview.com/pine-script-docs/concepts/repainting/).

## Multi-market prices

Hourly OANDA bars from the `OANDA_*` datasets at https://huggingface.co/bunqi. No licence or documentation is given, so the files are not redistributed. Gold was checked against the XAU/USD history: hourly return correlation 0.996, median price gap 1.25 bps.
