from __future__ import annotations

from pathlib import Path

from alpha_mm.core.events import BookSnapshot, SignalState, TargetQuotes, TradeEvent
from alpha_mm.execution.paper_sim import PaperExecutionEngine, PaperSimConfig
from alpha_mm.signals.alpha import LinearAlphaConfig, LinearMicrostructureAlpha
from alpha_mm.signals.features import FeatureConfig, FeatureEngine
from alpha_mm.signals.world_risk import default_normal_state
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter, QuoterConfig


def _book(symbol: str = "SOLUSDT", bid: float = 100.00, ask: float = 100.01, ts_ns: int = 1_000_000_000) -> BookSnapshot:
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


def _signal(symbol: str = "SOLUSDT", mid: float = 100.005, alpha_bps: float = 0.0, toxic: bool = False) -> SignalState:
    return SignalState(
        symbol=symbol,
        ts_local_ns=1_000_000_000,
        mid=mid,
        alpha_hat=mid * alpha_bps * 1e-4,
        sigma=0.01,
        kappa=200.0,
        toxic=toxic,
        obi_l5=0.0,
        ofi=0.0,
        trade_imbalance=0.0,
    )


def test_entry_only_edge_lets_reducing_side_skew_inside_fee_floor() -> None:
    cfg = QuoterConfig(
        maker_fee=0.00020,
        min_edge_bps=2.0,
        enforce_side_edge_mode="entry_only",
        inventory_skew_bps_at_limit=10.0,
        max_notional_usd=1500.0,
        base_order_notional_usd=250.0,
    )
    q = AvellanedaStoikovQuoter(cfg)
    book = _book()
    macro = default_normal_state("NORMAL")
    # Heavy long position (near +$1500 cap): SELL reduces, BUY enters
    tgt = q.compute_quotes(book, _signal(alpha_bps=0.0), macro, position=14.0, total_pnl=0.0)
    assert tgt.ask_px is not None and tgt.bid_px is not None
    # Reducing ask should skew below the 3.0 bps entry floor (100.035), down toward passive best_ask
    assert tgt.ask_px < 100.03
    # Entry bid stays clamped strictly below (mid - edge) / (1 + fee)
    assert tgt.bid_px <= 99.97


def test_toxic_reduce_only_pulls_only_entry_side() -> None:
    cfg = QuoterConfig(
        enforce_side_edge_mode="entry_only",
        toxic_reduce_only=True,
        inventory_skew_bps_at_limit=6.0,
    )
    q = AvellanedaStoikovQuoter(cfg)
    macro = default_normal_state("NORMAL")
    tgt_long = q.compute_quotes(_book(), _signal(toxic=True), macro, position=5.0, total_pnl=0.0)
    assert tgt_long.bid_px is None and tgt_long.bid_qty == 0.0
    assert tgt_long.ask_px is not None and tgt_long.ask_qty > 0.0
    assert "REDUCE_ONLY" in tgt_long.reason

    tgt_flat = q.compute_quotes(_book(), _signal(toxic=True), macro, position=0.0, total_pnl=0.0)
    assert tgt_flat.bid_px is None and tgt_flat.ask_px is None


def test_alpha_pull_pulls_only_opposed_entry_side() -> None:
    cfg = QuoterConfig(
        enforce_side_edge_mode="entry_only",
        alpha_pull_bps=0.30,
        inventory_skew_bps_at_limit=6.0,
    )
    q = AvellanedaStoikovQuoter(cfg)
    macro = default_normal_state("NORMAL")
    # Bearish alpha (-0.8 bps) while flat: pulls entry BID, keeps ASK
    tgt_flat = q.compute_quotes(_book(), _signal(alpha_bps=-0.8), macro, position=0.0, total_pnl=0.0)
    assert tgt_flat.bid_px is None
    assert tgt_flat.ask_px is not None
    # Bearish alpha (-0.8 bps) while SHORT: BID is reducing, so it must remain active
    tgt_short = q.compute_quotes(_book(), _signal(alpha_bps=-0.8), macro, position=-5.0, total_pnl=0.0)
    assert tgt_short.bid_px is not None and tgt_short.bid_qty > 0.0


def test_paper_sim_edge_entry_only_allows_reducing_order() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(
        maker_fee=0.00020,
        latency_ms=0.0,
        min_edge_bps=2.0,
        edge_entry_only=True,
        post_only=True,
    ))
    book = _book(bid=100.00, ask=100.02, ts_ns=1_000_000_000)
    sim.on_book(book)
    # Seed a short position directly so BUY is reducing
    sim.get_account_state("SOLUSDT").position = -5.0
    # Submit a BUY inside the 3.0 bps floor (100.00) and a SELL inside the floor (100.02)
    sim.submit_quotes(TargetQuotes("SOLUSDT", 1_000_000_000, 100.00, 100.02, 1.0, 1.0, 100.01, "NORMAL"))
    sim.advance_time(1_000_000_000)
    active = sim.get_active_orders("SOLUSDT")
    assert active["BUY"] is not None   # reducing allowed
    assert active["SELL"] is None      # entry rejected by fee floor
    assert sim.get_account_state("SOLUSDT").edge_rejects == 1


def test_per_symbol_toxicity_and_alpha_weights() -> None:
    feat_cfg = FeatureConfig(
        toxicity_trade_imb_thresh=0.70,
        toxicity_min_trade_notional=25_000.0,
        toxicity_min_trade_notional_by_symbol={"SOLUSDT": 200_000.0, "SUIUSDT": 10_000.0},
    )
    eng = FeatureEngine(feat_cfg)
    eng.on_trade(TradeEvent("SOLUSDT", 1000, 1_000_000_000, 1, 100.0, 500.0, False))  # $50k
    eng.on_trade(TradeEvent("SUIUSDT", 1000, 1_000_000_000, 2, 1.0, 15_000.0, False))  # $15k
    fv_sol = eng.on_book(_book("SOLUSDT", 100.0, 100.02, 1_000_000_000))
    fv_sui = eng.on_book(_book("SUIUSDT", 1.0, 1.0002, 1_000_000_000))
    assert not fv_sol.toxic  # $50k < $200k override
    assert fv_sui.toxic      # $15k >= $10k override

    alpha_cfg = LinearAlphaConfig(
        max_alpha_bps=3.0,
        weights={"obi_l1": 0.0},
        weights_by_symbol={"SOLUSDT": {"obi_l1": 1.0}, "SUIUSDT": {"obi_l1": -1.0}},
    )
    model = LinearMicrostructureAlpha(alpha_cfg, feat_cfg)
    b_sol = BookSnapshot("SOLUSDT", 1000, 1_000_000_000, 1, [(100.0, 100.0)], [(100.02, 10.0)], 100.01, 0.02, 100.01, 0.8, 0.0)
    b_sui = BookSnapshot("SUIUSDT", 1000, 1_000_000_000, 1, [(1.0, 100.0)], [(1.0002, 10.0)], 1.0001, 0.0002, 1.0001, 0.8, 0.0)
    assert model.on_book(b_sol).alpha_hat > 0
    assert model.on_book(b_sui).alpha_hat < 0


def test_v3_yaml_loads_with_expected_settings() -> None:
    import yaml
    from scripts.run_live_paper import LivePaperRunner

    cfg = yaml.safe_load(Path("config/v3.yaml").read_text(encoding="utf-8"))
    runner = LivePaperRunner(cfg=cfg, macro_cfg_path=Path("config/macro_events.yaml"), enable_recorder=False, mock_mode=True)
    runner._init_live_components()
    assert runner.quoter.cfg.resolved_edge_mode == "entry_only"
    assert runner.quoter.cfg.min_edge_bps == 2.0
    assert runner.quoter.cfg.inventory_skew_bps_at_limit == 6.0
    assert runner.quoter.cfg.alpha_pull_bps == 0.3
    assert runner.quoter.cfg.toxic_reduce_only is True
    assert runner.exec_engine.engine.config.edge_entry_only is True
    assert runner.exec_engine.engine.config.min_edge_bps == 2.0
    runner.markouts.close()
