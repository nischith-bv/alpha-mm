import pytest

from alpha_mm.core.events import BookSnapshot, SignalState, TargetQuotes
from alpha_mm.core.quote_edge import edge_price_bounds
from alpha_mm.execution.paper_sim import PaperExecutionEngine, PaperSimConfig, NS_PER_MS
from alpha_mm.signals.world_risk import default_normal_state
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter, QuoterConfig


def book(mid=100.0, ts_ms=0):
    return BookSnapshot(
        "SOLUSDT", ts_ms, ts_ms * NS_PER_MS, ts_ms, [(mid - 0.1, 5)],
        [(mid + 0.1, 5)], mid, 0.2, mid, 0, 0,
    )


@pytest.mark.parametrize("alpha", [-0.5, 0.5])
def test_skewed_quotes_keep_both_sides_above_fee_and_edge(alpha):
    cfg = QuoterConfig()
    quoter = AvellanedaStoikovQuoter(cfg)
    snap = book()
    signal = SignalState("SOLUSDT", 0, 100, alpha, 0.02, 500, False, 0, 0, 0)
    target = quoter.compute_quotes(snap, signal, default_normal_state(), position=0)
    max_bid, min_ask = edge_price_bounds(100, cfg.maker_fee, cfg.min_edge_bps)
    assert target.bid_px <= max_bid
    assert target.ask_px >= min_ask
    assert target.bid_px < snap.asks[0][0]
    assert target.ask_px > snap.bids[0][0]


@pytest.mark.parametrize("side,new_mid", [("BUY", 99.98), ("SELL", 100.02)])
def test_activation_rejects_quote_that_lost_edge_in_flight(side, new_mid):
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=100, min_edge_bps=0.5))
    sim.on_book(book())
    target = TargetQuotes(
        "SOLUSDT", 0, 99.97 if side == "BUY" else None,
        100.03 if side == "SELL" else None,
        1 if side == "BUY" else 0, 1 if side == "SELL" else 0, 100, "test",
    )
    sim.submit_quotes(target)
    sim.on_book(book(new_mid, 50))
    sim.advance_time(100 * NS_PER_MS)
    assert sim.get_active_orders("SOLUSDT")[side] is None
    assert sim.get_account_state("SOLUSDT").edge_rejects == 1


def test_edge_violation_bypasses_requote_throttle():
    quoter = AvellanedaStoikovQuoter(QuoterConfig(min_requote_ticks=100))
    old = TargetQuotes("SOLUSDT", 0, 99.97, 100.03, 1, 1, 100, "test")
    quoter._last_quotes["SOLUSDT"] = old
    assert quoter.should_requote(old, book(99.98, 1))
