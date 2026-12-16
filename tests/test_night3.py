from __future__ import annotations

import math
from datetime import date, datetime, timezone

import pytest

from alpha_mm.core.events import BookSnapshot, MacroRiskState, SignalState, TradeEvent
from alpha_mm.signals.alpha import LinearAlphaConfig, LinearMicrostructureAlpha, ZeroAlphaModel
from alpha_mm.signals.features import FeatureConfig, FeatureEngine
from alpha_mm.signals.world_risk import (
    ScheduledMacroEvent,
    WorldRiskMonitor,
    combine_local_date_to_utc,
    default_normal_state,
)
from alpha_mm.strategy.quoter import (
    AvellanedaStoikovQuoter,
    QuoterConfig,
    SymbolSpec,
    round_down_tick,
    round_up_tick,
)


def _make_book(
    symbol: str = "SOLUSDT",
    bid: float = 100.00,
    ask: float = 100.02,
    bid_qty: float = 50.0,
    ask_qty: float = 50.0,
    ts_ns: int = 1_000_000_000,
) -> BookSnapshot:
    mid = 0.5 * (bid + ask)
    spread = ask - bid
    micro = (bid * ask_qty + ask * bid_qty) / (bid_qty + ask_qty)
    obi = (bid_qty - ask_qty) / (bid_qty + ask_qty)
    return BookSnapshot(
        symbol=symbol,
        ts_exchange_ms=ts_ns // 1_000_000,
        ts_local_ns=ts_ns,
        last_update_id=1,
        bids=[(bid, bid_qty), (bid - 0.01, bid_qty)],
        asks=[(ask, ask_qty), (ask + 0.01, ask_qty)],
        mid=mid,
        spread=spread,
        micro_price=micro,
        obi_l1=obi,
        obi_l5=obi,
    )


def test_trade_imbalance_respects_is_buyer_maker() -> None:
    engine = FeatureEngine(FeatureConfig(toxicity_min_trade_notional=1_000.0))
    ts = 1_000_000_000
    engine.on_book(_make_book(ts_ns=ts))

    # is_buyer_maker=False -> aggressive BUY -> positive trade imbalance
    engine.on_trade(
        TradeEvent("SOLUSDT", 1000, ts + 10_000_000, 1, 100.02, 20.0, is_buyer_maker=False)
    )
    fv_buy = engine.on_book(_make_book(ts_ns=ts + 20_000_000))
    assert fv_buy.trade_imbalance == pytest.approx(1.0)
    assert fv_buy.toxic is True  # 20 * 100.02 > 1,000 notional and |imb| == 1.0

    # is_buyer_maker=True -> aggressive SELL of 60 -> net signed = 20 - 60 = -40, total = 80 -> -0.5
    engine.on_trade(
        TradeEvent("SOLUSDT", 1030, ts + 30_000_000, 2, 100.00, 60.0, is_buyer_maker=True)
    )
    fv_sell = engine.on_book(_make_book(ts_ns=ts + 40_000_000))
    assert fv_sell.trade_imbalance == pytest.approx(-0.5)


def test_ofi_positive_on_bid_lift_and_alpha_clamping() -> None:
    alpha = LinearMicrostructureAlpha(LinearAlphaConfig(max_alpha_bps=2.0))
    s1 = alpha.on_book(_make_book(bid=100.00, ask=100.02, bid_qty=10.0, ask_qty=50.0, ts_ns=1_000_000_000))
    # Bid steps up to 100.01 with large size -> positive OFI & positive OBI
    s2 = alpha.on_book(_make_book(bid=100.01, ask=100.02, bid_qty=200.0, ask_qty=10.0, ts_ns=1_100_000_000))
    assert s2.ofi > 0.0
    assert s2.alpha_hat > 0.0
    assert abs(s2.alpha_hat) <= s2.mid * 2.0 * 1e-4 + 1e-12
    assert s1.sigma > 0.0 and s2.kappa > 0.0

    zero = ZeroAlphaModel()
    z = zero.on_book(_make_book(bid=100.01, ask=100.02, bid_qty=200.0, ask_qty=10.0, ts_ns=1_200_000_000))
    assert z.alpha_hat == 0.0


def test_quoter_reservation_price_fee_floor_and_post_only() -> None:
    cfg = QuoterConfig(
        maker_fee=0.00020,
        min_edge_bps=1.0,  # Round-trip fee floor = (4 + 1) bps = 5 bps -> $0.05 at $100
        gamma=0.2,
        tau_sec=30.0,
        max_notional_usd=2_000.0,
        base_order_notional_usd=500.0,
        symbols={"SOLUSDT": SymbolSpec(tick_size=0.01, step_size=0.01, min_qty=0.01)},
    )
    quoter = AvellanedaStoikovQuoter(cfg)
    book = _make_book(bid=100.00, ask=100.01)  # mid = 100.005
    sig = SignalState(
        symbol="SOLUSDT",
        ts_local_ns=book.ts_local_ns,
        mid=book.mid,
        alpha_hat=0.01,
        sigma=0.02,
        kappa=500.0,  # Tight A-S spread so fee floor binds
        toxic=False,
        obi_l5=0.0,
        ofi=0.0,
        trade_imbalance=0.0,
    )
    macro = default_normal_state()

    # Long 5 SOL -> reservation price shifts DOWN vs flat
    q_flat = quoter.compute_quotes(book, sig, macro, position=0.0)
    q_long = quoter.compute_quotes(book, sig, macro, position=5.0)
    expected_r_long = (book.mid + 0.01) - 5.0 * 0.2 * (0.02 ** 2) * 30.0
    assert q_long.reservation_px == pytest.approx(expected_r_long)
    assert q_long.reservation_px < q_flat.reservation_px

    # Fee floor >= 5 bps ($0.0500025), rounded outward -> spread >= $0.06
    assert q_flat.bid_px is not None and q_flat.ask_px is not None
    assert (q_flat.ask_px - q_flat.bid_px) >= 0.05
    # Post-only guard: never cross opposite BBO
    assert q_flat.bid_px < book.asks[0][0]
    assert q_flat.ask_px > book.bids[0][0]


def test_quoter_inventory_cap_kill_switch_and_throttle() -> None:
    cfg = QuoterConfig(
        max_notional_usd=500.0,
        base_order_notional_usd=200.0,
        max_drawdown_usd=50.0,
        min_requote_ticks=2,
        max_quote_age_ms=1000,
    )
    quoter = AvellanedaStoikovQuoter(cfg)
    book = _make_book(bid=100.00, ask=100.02, ts_ns=1_000_000_000)
    sig = SignalState("SOLUSDT", book.ts_local_ns, book.mid, 0.0, 0.02, 50.0, False, 0.0, 0.0, 0.0)
    macro = default_normal_state()

    # First tick always emits
    first = quoter.on_tick(book, sig, macro, position=0.0, total_pnl=20.0)
    assert first is not None and first.bid_px is not None and first.ask_px is not None

    # Identical tick 100ms later is throttled
    book2 = _make_book(bid=100.00, ask=100.02, ts_ns=1_100_000_000)
    assert quoter.on_tick(book2, sig, macro, position=0.0, total_pnl=20.0) is None

    # At max long inventory (5 SOL * $100 = $500) -> bid disabled immediately (bypasses throttle)
    capped = quoter.on_tick(book2, sig, macro, position=5.0, total_pnl=20.0)
    assert capped is not None
    assert capped.bid_px is None and capped.bid_qty == 0.0
    assert capped.ask_px is not None and capped.ask_qty > 0.0

    # Drawdown from peak +20 to -35 = 55 >= 50 -> kill-switch latches
    killed = quoter.on_tick(book2, sig, macro, position=0.0, total_pnl=-35.0)
    assert killed is not None
    assert killed.bid_px is None and killed.ask_px is None
    assert killed.reason == "KILL_SWITCH_DRAWDOWN"
    assert quoter.kill_switch_tripped is True


def test_decimal_tick_rounding() -> None:
    assert round_down_tick(100.019, 0.01) == 100.01
    assert round_up_tick(100.011, 0.01) == 100.02
    assert round_down_tick(2.12349, 0.0001) == 2.1234
    assert round_up_tick(2.12341, 0.0001) == 2.1235


def test_world_risk_dst_and_blackout_transitions(tmp_path) -> None:
    # Verify EST vs EDT conversion for 08:30 America/New_York
    winter_utc = combine_local_date_to_utc(date(2026, 12, 16), "08:30", "America/New_York")
    summer_utc = combine_local_date_to_utc(date(2026, 7, 15), "08:30", "America/New_York")
    assert winter_utc == datetime(2026, 12, 16, 13, 30, tzinfo=timezone.utc)
    assert summer_utc == datetime(2026, 7, 15, 12, 30, tzinfo=timezone.utc)

    monitor = WorldRiskMonitor(config_path=tmp_path / "missing.yaml", api_key="")
    cpi_time = datetime(2026, 12, 18, 13, 30, tzinfo=timezone.utc)
    monitor._events = [
        ScheduledMacroEvent(
            name="US CPI",
            event_utc=cpi_time,
            pre_caution_min=45,
            pre_defensive_min=10,
            post_defensive_min=15,
            post_caution_min=30,
            defensive_size_mult=0.0,
        )
    ]

    # T-60m -> NORMAL
    s_norm = monitor.evaluate(datetime(2026, 12, 18, 12, 30, tzinfo=timezone.utc))
    assert s_norm.risk_mode == "NORMAL" and s_norm.spread_mult == 1.0

    # T-20m -> CAUTION
    s_cau = monitor.evaluate(datetime(2026, 12, 18, 13, 10, tzinfo=timezone.utc))
    assert s_cau.risk_mode == "CAUTION" and s_cau.spread_mult == 1.5 and s_cau.size_mult == 0.5

    # T-5m -> DEFENSIVE (with CPI 0.0 size override)
    s_def = monitor.evaluate(datetime(2026, 12, 18, 13, 25, tzinfo=timezone.utc))
    assert s_def.risk_mode == "DEFENSIVE" and s_def.size_mult == 0.0

    # T+20m -> CAUTION
    s_post = monitor.evaluate(datetime(2026, 12, 18, 13, 50, tzinfo=timezone.utc))
    assert s_post.risk_mode == "CAUTION"

    # T+45m -> NORMAL
    s_done = monitor.evaluate(datetime(2026, 12, 18, 14, 15, tzinfo=timezone.utc))
    assert s_done.risk_mode == "NORMAL"