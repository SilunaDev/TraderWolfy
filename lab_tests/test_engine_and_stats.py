import json
import numpy as np, pandas as pd, pytest
from astra_lab import baseline as B
from astra_lab.data import collect, store, validate
from astra_lab.features import indicators as I, structure as S
from astra_lab.sim.engine import equity, simulate
from astra_lab.stats import metrics as M
from lab_tests.conftest import frame


def one(rows, side=1, dist=1.0, **k):
    s = np.zeros(len(rows), np.int8); s[0] = side; return simulate(frame(rows), s, np.full(len(rows), dist), **k).iloc[0]


def test_fill_is_next_open_and_target():
    t = one([[100, 101, 99, 100], [102, 102.5, 101.5, 102], [102, 104, 101.8, 103]]); assert (t.entry, t.exit, t.reason, t.net_r) == (102, 103.5, "TARGET", 1.5)
def test_stop_wins_when_both_touched():
    t = one([[100] * 4, [100, 102, 98, 100]]); assert t.reason == "STOP" and t.ambiguous == 1 and t.net_r == -1
def test_stop_checked_on_entry_bar():
    t = one([[100] * 4, [100, 100.2, 98.5, 100], [100, 103, 100, 102]]); assert t.reason == "STOP" and t.exit_i == 1
def test_gap_through_stop_fills_at_open():
    t = one([[100] * 4, [100, 100.5, 99.5, 100], [97, 98, 96, 97]]); assert t.exit == 97 and t.net_r == -3
def test_short_is_mirror():
    t = one([[100] * 4, [100, 100.5, 98.4, 99]], -1); assert t.reason == "TARGET" and t.net_r == 1.5
def test_costs_both_sides():
    t = one([[100] * 4, [100, 102, 99.5, 101]], cost=0.001); assert t.cost_r == pytest.approx(0.001 * 201.5) and t.net_r == pytest.approx(1.5 - 0.2015)
def test_time_exit():
    t = one([[100] * 4] + [[100, 100.1, 99.9, 100.05]] * 10, max_hold=3); assert t.reason == "TIME" and t.exit_i == 3
def test_funding_paid_by_longs_only_while_held():
    rows = [[100] * 4] + [[100, 100.1, 99.9, 100]] * 6; d = frame(rows); f = pd.DataFrame({"rate": [0.01, 0.5]}, [d.index[2], d.index[6]]); s = np.zeros(7, np.int8); s[0] = 1
    t = simulate(d, s, np.ones(7), 1.5, 3, 0, f).iloc[0]; assert t.funding_r == pytest.approx(1.0)
def test_one_position_at_a_time(bars):
    t = simulate(bars, np.ones(len(bars), np.int8), np.full(len(bars), 0.5)); assert (t.entry_i.values[1:] >= t.exit_i.values[:-1]).all() and len(t) > 100
def test_random_entries_have_no_edge_before_cost(bars):
    r = np.random.default_rng(0); t = simulate(bars, np.where(r.random(len(bars)) < .2, r.choice([-1, 1], len(bars)), 0), 2.5 * I.atr(*(bars[k].values for k in ("high", "low", "close")))); assert abs(t.net_r.mean()) < 0.2
def test_equity_compounds():
    t = pd.DataFrame({"net_r": [1.0, -1.0], "risk_pct": [.01, .01], "exit_time": pd.to_datetime(["2024-01-01 05:00", "2024-01-02 05:00"], utc=True)}); e = equity(t, pd.date_range("2024-01-01", "2024-01-03", tz="UTC"), 0.01); assert e.iloc[-1] == pytest.approx(1.01 * .99)

def test_dashboard_tracker_bugs_reproduced():
    """v1 tracker: an open trade replaced by a new signal vanishes from wins and losses, but still counts as a signal."""
    d = frame([[100, 100.1, 99.9, 100]] * 5 + [[100, 101.6, 100, 101]]); sg = pd.DataFrame({"sig": [1, 0, 1, 0, 0, 0], "stop_dist": 1.0}); s, t = B.pine_live_stats(d, sg, "2024-01-01")
    assert s["signals"] == 2 and s["wins"] == 1 and s["overwritten"] == 1 and s["shown_win_rate"] == 50 and s["resolved_win_rate"] == 100
def test_dashboard_phantom_loss_on_signal_bar():
    d = frame([[97, 100.1, 96, 100], [100, 101.6, 100, 101]]); s, t = B.pine_live_stats(d, pd.DataFrame({"sig": [1, 0], "stop_dist": 1.0}), "2024-01-01"); assert t.outcome[0] == "LOSS_ON_SIGNAL_BAR"

def test_adx_scale_and_legacy_bug(bars):
    from research.features.primitives import adx_dmi
    d = bars.iloc[:1500]; a = I.dmi(d.high.values, d.low.values, d.close.values)[2]; assert np.nanmax(a) <= 100; assert np.nanmedian(adx_dmi(d.high, d.low, d.close)[0].values / a) == pytest.approx(14, rel=1e-3)
def test_indicator_values():
    x = np.arange(1.0, 40); assert I.sma(x, 3)[2] == 2 and I.ema(x, 3)[2] == 2 and I.ema(x, 3)[3] == 3; assert I.rsi(x)[-1] == 100; assert I.percentrank(x, 10)[-1] == 100 and I.highest(x, 5)[-1] == 39 and np.isnan(I.lowest(x, 5)[3])
def test_structure_retest_not_on_creation_bar(bars):
    e = S.events(*(bars[k].values for k in ("open", "high", "low", "close", "volume")), I.atr(bars.high.values, bars.low.values, bars.close.values)); assert e.shape == (10, len(bars)) and (np.abs(e).sum(1) > 0).all()

def test_wilson_known():
    lo, hi = M.wilson(7, 21); assert lo == pytest.approx(0.172, abs=2e-3) and hi == pytest.approx(0.546, abs=2e-3)
def test_bootstrap_coverage():
    r = np.random.default_rng(3); hit = 0
    for i in range(150): b = M.block_bootstrap_mean(r.normal(.1, 1, 150), 300, 1, i); hit += np.percentile(b, 2.5) <= .1 <= np.percentile(b, 97.5)
    assert 0.88 <= hit / 150 <= 0.99
def test_bh_fdr(): assert M.bh_fdr([.001, .02, .8, .9], .1).tolist() == [True, True, False, False]
def test_dsr_penalises_trials():
    r = np.random.default_rng(1).normal(.15, 1, 300); assert M.deflated_sharpe(r, 500, .01) < M.deflated_sharpe(r, 5, .01)
def test_verdict_small_sample():
    t = simulate(frame([[100] * 4, [100, 102, 99.5, 101]]), np.array([1, 0]), np.ones(2)); assert M.summarize(t)["verdict"] == "INSUFFICIENT_SAMPLE"
def test_drawdown_counts_initial_capital(): assert M.drawdown(pd.Series([.9, .95])).min() == pytest.approx(-.1)

def test_validation_flags_problems(bars):
    d = bars.iloc[:100].drop(bars.index[[10, 11]]); d.iloc[5, 1] = 1.0; r = validate.report(d); assert r["missing_bars"] == 2 and r["gap_events"] == 1 and r["ohlc_violations"] == 1; assert len(validate.clean(d)) == 97
def test_microsecond_timestamps(): assert collect.to_utc(pd.Series([1735689600000, 1735689600000000])).nunique() == 1
def test_holdout_is_sealed(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SEAL", tmp_path / "s.json"); store._seal("x", "a"); store._seal("x", "a")
    with pytest.raises(RuntimeError): store._seal("x", "b")
    assert len(json.loads((tmp_path / "s.json").read_text())) == 2
