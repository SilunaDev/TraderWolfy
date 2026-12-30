# Architecture and usage

## Install

Needs Python 3.12. Run from the project folder.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-lab.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Run

| Task | Command (prefix with `.venv\Scripts\python.exe -W ignore -m`) |
|---|---|
| Download data | `astra_lab.data.collect --oi` |
| Validate data | `astra_lab.data.validate` |
| Paper trader (Ctrl+C stops it) | `astra_lab.paper.live` |
| Dashboard at http://127.0.0.1:8765 | `astra_lab.report.server` |
| Tests | `pytest lab_tests` |
| Audit v1 | `astra_lab.experiments.baseline_study` |
| Test one market and timeframe | `astra_lab.experiments.methods BTC 4h` |
| Models | `astra_lab.ml.study BTC tab` (or `seq`) |

`baseline_study` also reads `data/repro_xau_15m.parquet`, a snapshot of recent gold bars; copy `XAU_PERP_15m.parquet` to that name to recreate it.
Do not rerun `select` and then `holdout`: a changed specification is refused by design. New ideas need new data.

## Start automatically at sign-in (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\autostart.ps1
```

This registers two Task Scheduler entries for the current user and starts them without a window. To stop one until the next sign-in, end `TraderWolfy-Paper.exe` or `TraderWolfy-Dashboard.exe` in Task Manager > Details. Add `-Remove` to stop both and turn autostart off. Logs are `data/service_paper.log` and `data/service_dashboard.log`. If the project folder moves, run the script again.

## Modules (`astra_lab/`)

| Module | Job |
|---|---|
| `config` | Markets, costs, seed, configuration hash |
| `data/collect`, `validate`, `store` | Download, quality checks, splits and the holdout lock |
| `features/indicators`, `structure` | Causal indicators; objective SMC, Dow, Wyckoff and Fibonacci events |
| `signals/library` | One independent function per methodology |
| `baseline` | Exact port of v1 and its panel, bugs included |
| `sim/engine` | The one simulator, shared by backtests and paper trading |
| `stats/metrics` | Performance and uncertainty |
| `ml/` | Features and model comparison |
| `experiments/` | Studies, plus an append-only ledger |
| `paper/live` | Read-only feeds, stale-data checks, reconnects, virtual trades |
| `report/` | Dashboard server and page |

`lab_results/` holds the evidence. `data/` holds downloads and the paper database, and is not committed.

## Paper trader

- Uses public Binance endpoints only. It contains no order or login code, and a test checks this.
- Runs v1 on BTC and the gold perpetual (15m), and the four frozen rules on BTC (4h).
- Each signal is stored when first seen, then compared with a later recomputation.
- Candles and order books use separate Binance routes, each monitored on its own.
- A forward result needs roughly 200 closed trades per strategy before it means much.

## Pine v2

`pine/astra_v2_research.pine` keeps v1's entry rules and fixes the bookkeeping. Set **Cost per side** to your broker's real figure. It compiled in TradingView on 30 December 2026. A free plan loads 5,000 bars, so on 15-minute gold the panel forgets trades older than roughly 47 trading days.
