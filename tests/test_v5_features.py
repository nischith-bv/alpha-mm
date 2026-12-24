from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from alpha_mm.analytics.markouts import MarkoutTracker
from alpha_mm.core.events import BookSnapshot, FillEvent, SignalState, TargetQuotes, TradeEvent
from alpha_mm.execution.paper_sim import NS_PER_MS, PaperExecutionEngine, PaperSimConfig
from alpha_mm.signals.world_risk import default_normal_state
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter, QuoterConfig, SymbolSpec


def _book(symbol: str = "SOLUSDT", mid: float = 100.0, spread: float = 0.02, ts_sec: float = 0.0) -> BookSnapshot:
    bid, ask = round(mid - spread / 2, 4), round(mid + spread / 2, 4)
    ts_ns = int(ts_sec * 1e9)
    return BookSnapshot(
        symbol=symbol, ts_exchange_ms=ts_ns // 1_000_000, ts_local_ns=ts_ns, last_update_id=1,
        bids=[(bid, 10.0)], asks=[(ask, 10.0)], mid=mid, spread=spread, micro_price=mid, obi_l1=0.0, obi_l5=0.0,
    )


def _sig(symbol: str = "SOLUSDT", mid: float = 100.0, sigma_bps: float = 0.8, ts_sec: float = 0.0) -> SignalState:
    return SignalState(symbol, int(ts_sec * 1e9), mid, 0.0, mid * sigma_bps * 1e-4, 200.0, False, 0.0, 0.0, 0.0)


def test_vol_gate_hysteresis_and_min_hold_spike_then_calm() -> None:
    cfg = QuoterConfig(
        enforce_side_edge_mode="entry_only",
        no_flip_on_reduce=True,
        dust_notional_usd=25.0,
        max_entry_sigma_bps_by_symbol={"SOLUSDT": 2.0},
        vol_gate_exit_ratio=0.80,
        vol_gate_min_hold_sec=30.0,
        vol_gate_size_mult=0.5,
        vol_gate_max_notional_mult=0.5,
    )
    q = AvellanedaStoikovQuoter(cfg)
    macro = default_normal_state("NORMAL")

    # Normal calm: both sides quoted
    t0 = q.compute_quotes(_book(ts_sec=1), _sig(sigma_bps=1.0, ts_sec=1), macro, position=0.0)
    assert t0.bid_px is not None and t0.ask_px is not None and not q.is_vol_gate_active("SOLUSDT")

    # Spike trips gate -> flat becomes fully pulled
    t1 = q.compute_quotes(_book(ts_sec=2), _sig(sigma_bps=2.2, ts_sec=2), macro, position=0.0)
    assert t1.bid_px is None and t1.ask_px is None and q.is_vol_gate_active("SOLUSDT")
    assert "VOL_RO" in t1.reason

    # Dust position ($1) must NOT unlock reducing side during gate
    t_dust = q.compute_quotes(_book(ts_sec=3), _sig(sigma_bps=2.2, ts_sec=3), macro, position=0.01)
    assert t_dust.bid_px is None and t_dust.ask_px is None

    # Real long position ($500) keeps reducing ASK alive, pulls entry BID
    t_long = q.compute_quotes(_book(ts_sec=4), _sig(sigma_bps=2.2, ts_sec=4), macro, position=5.0)
    assert t_long.bid_px is None and t_long.ask_px is not None and t_long.ask_qty > 0.0

    # Sigma drops to 1.7 (below 2.0, ABOVE 0.80*2.0=1.6) AND <30s -> stays active!
    q.compute_quotes(_book(ts_sec=20), _sig(sigma_bps=1.7, ts_sec=20), macro, position=0.0)
    assert q.is_vol_gate_active("SOLUSDT")

    # Past 30s, sigma=1.7 still > 1.6 hysteresis floor -> stays active!
    q.compute_quotes(_book(ts_sec=35), _sig(sigma_bps=1.7, ts_sec=35), macro, position=0.0)
    assert q.is_vol_gate_active("SOLUSDT")

    # Past 30s AND sigma=1.5 <= 1.6 -> clears cleanly and resumes quoting!
    t_clear = q.compute_quotes(_book(ts_sec=36), _sig(sigma_bps=1.5, ts_sec=36), macro, position=0.0)
    assert not q.is_vol_gate_active("SOLUSDT")
    assert t_clear.bid_px is not None and t_clear.ask_px is not None


def test_vol_gate_fast_10s_price_move_trigger() -> None:
    cfg = QuoterConfig(
        enforce_side_edge_mode="entry_only",
        max_entry_sigma_bps_by_symbol={"SOLUSDT": 2.0},
        vol_gate_fast_ret_bps=40.0,
        vol_gate_min_hold_sec=30.0,
    )
    q = AvellanedaStoikovQuoter(cfg)
    macro = default_normal_state("NORMAL")
    q.compute_quotes(_book(mid=100.0, ts_sec=1), _sig(sigma_bps=0.8, ts_sec=1), macro, position=0.0)
    assert not q.is_vol_gate_active("SOLUSDT")
    # Jump +0.50% (50 bps) in 5s while slow EWMA sigma is still only 0.8 bps!
    t_jump = q.compute_quotes(_book(mid=100.5, ts_sec=6), _sig(sigma_bps=0.8, ts_sec=6), macro, position=0.0)
    assert q.is_vol_gate_active("SOLUSDT")
    assert t_jump.bid_px is None and t_jump.ask_px is None


def test_vol_gate_cancel_latency_allows_inflight_fill_within_cap() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(
        latency_ms=100.0, maker_fee=0.0002, max_position_notional_usd=250.0,
        apply_actions_in_wire_order=True, strict_print_through_fill=True,
    ))
    sim.on_book(_book(mid=100.0, spread=0.02, ts_sec=0.0))
    sim.submit_quotes(TargetQuotes("SOLUSDT", 0, 99.99, None, 2.0, 0.0, 100.0, "NORMAL"))
    sim.advance_time(100 * NS_PER_MS)
    # Gate trips -> sends cancel at t=110ms (effective t=210ms)
    sim.submit_quotes(TargetQuotes("SOLUSDT", 110 * NS_PER_MS, None, None, 0.0, 0.0, 100.0, "VOL_RO"))
    # Strict through-print arrives at t=150ms (during cancel latency) -> fills 2.0 within cap
    fills = sim.on_trade(TradeEvent("SOLUSDT", 150, 150 * NS_PER_MS, 1, 99.98, 0.5, True))
    assert len(fills) == 1 and fills[0].qty == pytest.approx(2.0)
    sim.advance_time(210 * NS_PER_MS)
    assert sim.get_active_orders("SOLUSDT")["BUY"] is None


def test_resize_threshold_preserves_queue_on_small_size_jitter() -> None:
    q = AvellanedaStoikovQuoter(QuoterConfig(min_requote_qty_frac=0.15, max_quote_age_ms=5000))
    b = _book(ts_sec=1.0)
    prev = TargetQuotes("SOLUSDT", int(1e9), 99.96, 100.04, 2.50, 2.50, 100.0, "NORMAL")
    q._last_quotes["SOLUSDT"] = prev
    # 4% size jitter (< 15% threshold) -> keep resting order!
    small = TargetQuotes("SOLUSDT", int(1.5e9), 99.96, 100.04, 2.40, 2.50, 100.0, "NORMAL")
    assert not q.should_requote(small, b, position=0.0)
    # 20% size change (>= 15% threshold) -> replace!
    big = TargetQuotes("SOLUSDT", int(1.5e9), 99.96, 100.04, 2.00, 2.50, 100.0, "NORMAL")
    assert q.should_requote(big, b, position=0.0)


def test_fill_context_persists_without_breaking_fills_table() -> None:
    tr = MarkoutTracker(db_path=":memory:")
    tr.on_fill(FillEvent("SOLUSDT", "o1", "BUY", 100.0, 2.0, 0.04, 100.02, 50.0, "NORMAL", 1_000_000_000))
    tr.record_fill_context(
        fill_row_id=tr._last_fill_row_id, order_id="o1", symbol="SOLUSDT", ts_fill_ns=1_000_000_000,
        role="ENTRY", sigma_bps=1.2, alpha_bps=0.45, vol_gate_active=False, fast_ret_10s_bps=8.0, pos_before_usd=0.0,
    )
    row = tr._conn.execute("SELECT role, sigma_bps, alpha_bps, vol_gate_active FROM fill_context").fetchone()
    assert tuple(row) == ("ENTRY", 1.2, 0.45, 0)
    tr.close()


def test_replay_backtest_parity_with_live_config() -> None:
    from scripts.replay_backtest import _ReplayExecutionBridge
    bridge = _ReplayExecutionBridge(
        maker_fee=0.00020, latency_ms=100.0, min_latency_ms=80.0, max_latency_ms=150.0, random_seed=7,
        max_position_notional_usd=1500.0, min_edge_bps=2.0, edge_entry_only=True, dust_notional_usd=25.0,
        min_edge_bps_by_symbol={"NEARUSDT": 0.5}, max_position_notional_usd_by_symbol={"NEARUSDT": 600.0},
    )
    cfg = bridge.sim.config
    assert cfg.min_latency_ms == 80.0 and cfg.max_latency_ms == 150.0 and cfg.random_seed == 7
    assert cfg.edge_entry_only is True and cfg.dust_notional_usd == 25.0
    assert cfg.apply_actions_in_wire_order is True and cfg.strict_print_through_fill is True
    assert cfg.min_edge_bps_by_symbol["NEARUSDT"] == 0.5
    assert cfg.max_position_notional_usd_by_symbol["NEARUSDT"] == 600.0
    bridge.close()


def test_v5_and_v4_control_configs_load_cleanly() -> None:
    from scripts.run_live_paper import LivePaperRunner

    cfg5 = yaml.safe_load(Path("config/v5.yaml").read_text(encoding="utf-8"))
    r5 = LivePaperRunner(cfg=cfg5, macro_cfg_path=Path("config/macro_events.yaml"), enable_recorder=False, mock_mode=True)
    r5._init_live_components()
    assert r5.symbols == ["SOLUSDT", "SUIUSDT", "NEARUSDT"]
    assert r5.record_only_symbols == ["LTCUSDT", "UNIUSDT", "DOGEUSDT", "INJUSDT", "WIFUSDT"]
    assert r5.quoter.cfg.symbols["NEARUSDT"].min_edge_bps == 0.5
    assert r5.quoter.cfg.symbols["NEARUSDT"].base_order_notional_usd == 100.0
    assert r5.quoter.cfg.max_entry_sigma_bps_by_symbol == {"SOLUSDT": 2.0, "SUIUSDT": 2.0, "NEARUSDT": 1.5}
    assert r5.exec_engine.engine.config.min_edge_bps_by_symbol["NEARUSDT"] == 0.5
    assert r5.exec_engine.engine.config.max_position_notional_usd_by_symbol["NEARUSDT"] == 600.0
    r5.markouts.close()

    cfg4 = yaml.safe_load(Path("config/v4_control.yaml").read_text(encoding="utf-8"))
    r4 = LivePaperRunner(cfg=cfg4, macro_cfg_path=Path("config/macro_events.yaml"), enable_recorder=False, mock_mode=True)
    r4._init_live_components()
    assert r4.symbols == ["SOLUSDT", "SUIUSDT"]
    assert r4.quoter.cfg.max_entry_sigma_bps_by_symbol == {}
    r4.markouts.close()
