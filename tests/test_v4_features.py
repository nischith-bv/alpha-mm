from __future__ import annotations

from pathlib import Path

import yaml

from alpha_mm.core.events import BookSnapshot, SignalState, TargetQuotes
from alpha_mm.execution.paper_sim import PaperExecutionEngine, PaperSimConfig
from alpha_mm.signals.alpha import LinearAlphaConfig, LinearMicrostructureAlpha
from alpha_mm.signals.features import FeatureConfig, FeatureEngine
from alpha_mm.signals.world_risk import default_normal_state
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter, QuoterConfig


def _book(symbol: str = "SOLUSDT", bid: float = 100.00, ask: float = 100.02, ts_ns: int = 1_000_000_000) -> BookSnapshot:
    mid = 0.5 * (bid + ask)
    return BookSnapshot(
        symbol=symbol,
        ts_exchange_ms=ts_ns // 1_000_000,
        ts_local_ns=ts_ns,
        last_update_id=1,
        bids=[(bid, 50.0)],
        asks=[(ask, 50.0)],
        mid=mid,
        spread=ask - bid,
        micro_price=mid,
        obi_l1=0.0,
        obi_l5=0.0,
    )


def _sig(symbol: str = "SOLUSDT", mid: float = 100.01, alpha_bps: float = 0.0, toxic: bool = False) -> SignalState:
    return SignalState(symbol, 1_000_000_000, mid, mid * alpha_bps * 1e-4, 0.01, 200.0, toxic, 0.0, 0.0, 0.0)


def test_dust_position_does_not_bypass_entry_guards() -> None:
    cfg = QuoterConfig(
        maker_fee=0.00020,
        min_edge_bps=2.0,
        enforce_side_edge_mode="entry_only",
        no_flip_on_reduce=True,
        dust_notional_usd=25.0,
        alpha_pull_bps=0.30,
        toxic_reduce_only=True,
        inventory_skew_bps_at_limit=4.0,
    )
    q = AvellanedaStoikovQuoter(cfg)
    macro = default_normal_state("NORMAL")
    # $1.00 long dust (0.01 SOL @ $100) must be treated as flat!
    tgt = q.compute_quotes(_book(), _sig(alpha_bps=0.8), macro, position=0.01)
    assert tgt.ask_px is None  # alpha pull still blocks entry SELL
    tgt_tox = q.compute_quotes(_book(), _sig(toxic=True), macro, position=0.01)
    assert tgt_tox.bid_px is None and tgt_tox.ask_px is None


def test_no_flip_clamps_reducing_qty_to_abs_position() -> None:
    cfg = QuoterConfig(
        maker_fee=0.00020,
        min_edge_bps=2.0,
        enforce_side_edge_mode="entry_only",
        no_flip_on_reduce=True,
        dust_notional_usd=25.0,
        exit_min_edge_bps=0.0,
        inventory_skew_bps_at_limit=4.0,
        base_order_notional_usd=250.0,
    )
    q = AvellanedaStoikovQuoter(cfg)
    macro = default_normal_state("NORMAL")
    # $100 long (1.0 SOL @ $100) < $250 base order -> reducing SELL must be capped at 1.00
    tgt = q.compute_quotes(_book(), _sig(), macro, position=1.0)
    assert tgt.ask_qty == 1.0
    assert tgt.ask_px is not None and tgt.ask_px >= 100.01  # respects 0.0 bps mid exit floor


def test_paper_sim_dust_notional_rejects_unprotected_flip() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(
        maker_fee=0.00020,
        latency_ms=0.0,
        min_edge_bps=2.0,
        edge_entry_only=True,
        dust_notional_usd=25.0,
        post_only=True,
    ))
    sim.on_book(_book(bid=100.00, ask=100.02))
    sim.get_account_state("SOLUSDT").position = -0.01  # -$1.00 short dust
    # BUY inside the 3.0 bps entry floor must be rejected because -$1 dust is NOT material!
    sim.submit_quotes(TargetQuotes("SOLUSDT", 1_000_000_000, 100.00, None, 2.5, 0.0, 100.01, "NORMAL"))
    sim.advance_time(1_000_000_000)
    assert sim.get_active_orders("SOLUSDT")["BUY"] is None
    assert sim.get_account_state("SOLUSDT").edge_rejects == 1


def test_ret_30s_and_ret_60s_mean_reversion_features() -> None:
    eng = FeatureEngine(FeatureConfig())
    # Feed 65 seconds rising from 100.00 to 101.00 (+100 bps over 60s)
    fv = None
    for s in range(0, 66):
        px = 100.0 + (s / 65.0)
        fv = eng.on_book(_book(bid=px - 0.01, ask=px + 0.01, ts_ns=(s + 1) * 1_000_000_000))
    assert fv is not None
    assert fv.ret_30s_bps > 40.0
    assert fv.ret_60s_bps > 80.0

    # Negative ret_60s_bps weight pushes alpha negative after rally
    alpha = LinearMicrostructureAlpha(
        LinearAlphaConfig(max_alpha_bps=3.0, weights={"ret_60s_bps": -0.03}),
        FeatureConfig(),
    )
    assert alpha.predict_alpha_bps(fv) < -2.0


def test_v4_yaml_and_record_only_symbols_load() -> None:
    from scripts.run_live_paper import LivePaperRunner

    cfg = yaml.safe_load(Path("config/v4.yaml").read_text(encoding="utf-8"))
    runner = LivePaperRunner(cfg=cfg, macro_cfg_path=Path("config/macro_events.yaml"), enable_recorder=False, mock_mode=True)
    runner._init_live_components()
    assert runner.symbols == ["SOLUSDT", "SUIUSDT"]
    assert runner.record_only_symbols == ["NEARUSDT", "APTUSDT"]
    assert runner.ws_feed.symbols == ["SOLUSDT", "SUIUSDT", "NEARUSDT", "APTUSDT"]
    assert set(runner.store.to_payload()["symbols"].keys()) == {"SOLUSDT", "SUIUSDT"}
    assert runner.quoter.cfg.no_flip_on_reduce is True
    assert runner.quoter.cfg.dust_notional_usd == 25.0
    assert runner.quoter.cfg.exit_min_edge_bps == 0.0
    assert runner.quoter.cfg.inventory_skew_bps_at_limit == 4.0
    assert runner.exec_engine.engine.config.dust_notional_usd == 25.0
    runner.markouts.close()
