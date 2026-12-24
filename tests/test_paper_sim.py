from __future__ import annotations

import pytest

from alpha_mm.core.events import BookSnapshot, TargetQuotes, TradeEvent
from alpha_mm.execution.paper_sim import NS_PER_MS, PaperExecutionEngine, PaperSimConfig


def _make_book(
    ts_ms: int,
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
    symbol: str = "SOLUSDT",
) -> BookSnapshot:
    best_bid, best_ask = bids[0][0], asks[0][0]
    mid = (best_bid + best_ask) / 2.0
    spread = best_ask - best_bid
    return BookSnapshot(
        symbol=symbol,
        ts_exchange_ms=ts_ms,
        ts_local_ns=ts_ms * NS_PER_MS,
        last_update_id=ts_ms,
        bids=bids,
        asks=asks,
        mid=mid,
        spread=spread,
        micro_price=mid,
        obi_l1=0.0,
        obi_l5=0.0,
    )


def _make_trade(
    ts_ms: int,
    price: float,
    qty: float,
    is_buyer_maker: bool,
    symbol: str = "SOLUSDT",
) -> TradeEvent:
    return TradeEvent(
        symbol=symbol,
        ts_exchange_ms=ts_ms,
        ts_local_ns=ts_ms * NS_PER_MS,
        agg_trade_id=ts_ms,
        price=price,
        qty=qty,
        is_buyer_maker=is_buyer_maker,
    )


def _make_quotes(
    ts_ms: int,
    bid_px: float | None,
    ask_px: float | None,
    bid_qty: float = 10.0,
    ask_qty: float = 10.0,
    symbol: str = "SOLUSDT",
) -> TargetQuotes:
    return TargetQuotes(
        symbol=symbol,
        ts_local_ns=ts_ms * NS_PER_MS,
        bid_px=bid_px,
        ask_px=ask_px,
        bid_qty=bid_qty,
        ask_qty=ask_qty,
        reservation_px=100.0,
        reason="test",
    )


def test_latency_gates_order_activation_and_cancel_in_flight() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=100.0, maker_fee=0.0002))
    sim.on_book(_make_book(0, bids=[(100.0, 5.0)], asks=[(100.1, 5.0)]))

    # Submit bid at t=0ms -> activates at t=100ms with queue_ahead=5.0
    sim.submit_quotes(_make_quotes(0, bid_px=100.0, ask_px=None, bid_qty=2.0))
    assert sim.get_active_orders("SOLUSDT")["BUY"] is None

    # Trade at t=50ms arrives BEFORE order is live -> must NOT fill
    assert sim.on_trade(_make_trade(50, price=100.0, qty=20.0, is_buyer_maker=True)) == []

    # At t=100ms, order activates; now request cancel at t=110ms (effective t=210ms)
    sim.advance_time(100 * NS_PER_MS)
    assert sim.get_active_orders("SOLUSDT")["BUY"] is not None
    sim.cancel_all("SOLUSDT", ts_local_ns=110 * NS_PER_MS)

    # Trade at t=150ms hits BEFORE cancel arrives at t=210ms -> adverse fill!
    fills = sim.on_trade(_make_trade(150, price=100.0, qty=7.0, is_buyer_maker=True))
    assert len(fills) == 1
    assert fills[0].side == "BUY"
    assert fills[0].qty == pytest.approx(2.0)
    assert fills[0].queue_ahead_start == pytest.approx(5.0)
    assert fills[0].fee == pytest.approx(2.0 * 100.0 * 0.0002)


def test_fifo_queue_depletion_and_is_buyer_maker_direction() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=0.0, maker_fee=0.0002))
    sim.on_book(_make_book(0, bids=[(100.0, 10.0)], asks=[(100.1, 8.0)]))
    sim.submit_quotes(_make_quotes(0, bid_px=100.0, ask_px=100.1, bid_qty=5.0, ask_qty=4.0))

    # Aggressive BUY (is_buyer_maker=False) at 100.0 must NOT deplete resting BUY queue
    assert sim.on_trade(_make_trade(10, price=100.0, qty=50.0, is_buyer_maker=False)) == []
    assert sim.get_active_orders("SOLUSDT")["BUY"].queue_ahead == pytest.approx(10.0)

    # Aggressive SELL (is_buyer_maker=True) of 6.0 at 100.0 -> only shrinks queue to 4.0
    assert sim.on_trade(_make_trade(20, price=100.0, qty=6.0, is_buyer_maker=True)) == []
    assert sim.get_active_orders("SOLUSDT")["BUY"].queue_ahead == pytest.approx(4.0)

    # Next aggressive SELL of 7.0 at 100.0 -> clears 4.0 queue, fills 3.0 of our 5.0
    fills = sim.on_trade(_make_trade(30, price=100.0, qty=7.0, is_buyer_maker=True))
    assert len(fills) == 1
    assert fills[0].qty == pytest.approx(3.0)
    assert sim.get_active_orders("SOLUSDT")["BUY"].remaining_qty == pytest.approx(2.0)

    # Re-submitting identical quote preserves queue priority on remaining 2.0
    sim.submit_quotes(_make_quotes(35, bid_px=100.0, ask_px=100.1, bid_qty=5.0, ask_qty=4.0))
    assert sim.get_active_orders("SOLUSDT")["BUY"].queue_ahead == pytest.approx(0.0)

    # Aggressive SELL at 100.1 (is_buyer_maker=True) must NOT lift resting SELL ask
    assert sim.on_trade(_make_trade(40, price=100.1, qty=50.0, is_buyer_maker=True)) == []

    # Aggressive BUY at 100.1 (is_buyer_maker=False) of 12.0 -> clears 8.0 queue, fills 4.0
    ask_fills = sim.on_trade(_make_trade(50, price=100.1, qty=12.0, is_buyer_maker=False))
    assert len(ask_fills) == 1
    assert ask_fills[0].side == "SELL"
    assert ask_fills[0].qty == pytest.approx(4.0)
    assert sim.get_active_orders("SOLUSDT")["SELL"] is None


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_print_through_respects_direction_queue_and_volume(side) -> None:
    # Explicit legacy queue-bounded mode (strict_print_through_fill=False)
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=0.0, strict_print_through_fill=False))
    sim.on_book(_make_book(0, bids=[(100.0, 2.0)], asks=[(100.2, 2.0)]))
    sim.submit_quotes(_make_quotes(0, bid_px=100.0, ask_px=100.2, bid_qty=3.0, ask_qty=3.0))

    through_px = 99.9 if side == "BUY" else 100.3
    buyer_maker = side == "BUY"
    assert sim.on_trade(_make_trade(10, through_px, 10, not buyer_maker)) == []
    assert sim.get_active_orders("SOLUSDT")[side].queue_ahead == pytest.approx(2)

    assert sim.on_trade(_make_trade(20, through_px, 1, buyer_maker)) == []
    fills = sim.on_trade(_make_trade(30, through_px, 1.5, buyer_maker))
    assert len(fills) == 1
    assert fills[0].side == side
    assert fills[0].price == pytest.approx(100.0 if side == "BUY" else 100.2)
    assert fills[0].qty == pytest.approx(0.5)
    assert sim.get_active_orders("SOLUSDT")[side].remaining_qty == pytest.approx(2.5)

    fills = sim.on_trade(_make_trade(40, through_px, 10, buyer_maker))
    assert fills[0].qty == pytest.approx(2.5)
    assert sim.get_active_orders("SOLUSDT")[side] is None


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_strict_print_through_fills_within_position_cap(side) -> None:
    # Default fixed CLOB rule: strict print-through fills remaining qty within cap
    sim = PaperExecutionEngine(
        PaperSimConfig(latency_ms=0.0, strict_print_through_fill=True, max_position_notional_usd=150.0)
    )
    sim.on_book(_make_book(0, bids=[(100.0, 50.0)], asks=[(100.2, 50.0)]))
    sim.submit_quotes(_make_quotes(0, bid_px=100.0, ask_px=100.2, bid_qty=3.0, ask_qty=3.0))

    through_px = 99.9 if side == "BUY" else 100.3
    buyer_maker = side == "BUY"
    # Wrong-side trade must NOT fill even if strictly through
    assert sim.on_trade(_make_trade(5, through_px, 1.0, not buyer_maker)) == []
    # Same-side strict print-through clears queue and fills capped at $150 / $100.1 mid
    fills = sim.on_trade(_make_trade(10, through_px, 0.1, buyer_maker))
    assert len(fills) == 1
    assert fills[0].side == side
    assert fills[0].qty == pytest.approx(150.0 / 100.1, rel=1e-4)
    assert sim.get_active_orders("SOLUSDT")[side] is None


def test_post_only_rejects_crossing_quotes() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=0.0, post_only=True))
    sim.on_book(_make_book(0, bids=[(100.0, 10.0)], asks=[(100.1, 10.0)]))

    # Bid >= best_ask and Ask <= best_bid must both be rejected
    sim.submit_quotes(_make_quotes(0, bid_px=100.1, ask_px=100.0, bid_qty=1.0, ask_qty=1.0))
    orders = sim.get_active_orders("SOLUSDT")
    assert orders["BUY"] is None
    assert orders["SELL"] is None
    assert sim.get_account_state("SOLUSDT").post_only_rejects == 2

import asyncio
from alpha_mm.core.interfaces import ExecutionEngine
from alpha_mm.execution.paper_sim import AsyncPaperExecutionEngine


def test_async_adapter_conforms_to_execution_engine_protocol() -> None:
    async def _run() -> None:
        adapter = AsyncPaperExecutionEngine(PaperSimConfig(latency_ms=0.0, maker_fee=0.0002))
        assert isinstance(adapter, ExecutionEngine)

        book = _make_book(0, bids=[(100.0, 5.0)], asks=[(100.1, 5.0)])
        await adapter.on_book(book)
        assert await adapter.submit_quotes(
            _make_quotes(0, bid_px=100.0, ask_px=100.1, bid_qty=2.0, ask_qty=2.0),
            book,
            risk_mode="NORMAL",
        ) == []

        fills = await adapter.on_trade(
            _make_trade(10, price=100.0, qty=7.0, is_buyer_maker=True),
            book,
        )
        assert len(fills) == 1
        assert adapter.get_position("SOLUSDT") == pytest.approx(2.0)

        await adapter.cancel_all("SOLUSDT", ts_local_ns=20 * NS_PER_MS)
        assert adapter.get_active_orders("SOLUSDT")["SELL"] is None

    asyncio.run(_run())

def test_superseded_inflight_quote_is_not_activated() -> None:
    # Opt-in legacy skip mode
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=100.0, apply_actions_in_wire_order=False))
    sim.on_book(_make_book(0, bids=[(100.0, 5.0)], asks=[(100.1, 5.0)]))
    sim.submit_quotes(_make_quotes(0, bid_px=99.9, ask_px=None, bid_qty=1.0))
    sim.submit_quotes(_make_quotes(50, bid_px=99.8, ask_px=None, bid_qty=1.0))

    sim.advance_time(100 * NS_PER_MS)
    assert sim.get_active_orders("SOLUSDT")["BUY"] is None

    sim.advance_time(150 * NS_PER_MS)
    active = sim.get_active_orders("SOLUSDT")["BUY"]
    assert active is not None
    assert active.price == pytest.approx(99.8)


def test_inflight_cancel_executes_in_wire_order_even_when_newer_quote_queued() -> None:
    # Default fixed FIFO wire-order rule: cancel arriving at t=100ms cancels resting order
    # even though a newer replacement quote was submitted at t=50ms (arriving at t=150ms).
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=100.0, apply_actions_in_wire_order=True))
    sim.on_book(_make_book(0, bids=[(100.0, 5.0)], asks=[(100.1, 5.0)]))
    sim.submit_quotes(_make_quotes(0, bid_px=100.0, ask_px=None, bid_qty=1.0))
    sim.advance_time(100 * NS_PER_MS)
    assert sim.get_active_orders("SOLUSDT")["BUY"] is not None

    # Cancel sent at t=110ms (effective t=210ms), then new quote sent at t=150ms (effective t=250ms)
    sim.submit_quotes(_make_quotes(110, bid_px=None, ask_px=None, bid_qty=0.0))
    sim.submit_quotes(_make_quotes(150, bid_px=99.9, ask_px=None, bid_qty=1.0))

    sim.advance_time(210 * NS_PER_MS)
    assert sim.get_active_orders("SOLUSDT")["BUY"] is None  # cancel executed on time!

    sim.advance_time(250 * NS_PER_MS)
    active = sim.get_active_orders("SOLUSDT")["BUY"]
    assert active is not None and active.price == pytest.approx(99.9)
def test_emergency_cancel_removes_active_orders_immediately() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=0.0))
    sim.on_book(_make_book(0, bids=[(100.0, 5.0)], asks=[(100.1, 5.0)]))

    sim.submit_quotes(
        _make_quotes(0, bid_px=100.0, ask_px=100.1, bid_qty=2.0, ask_qty=2.0)
    )

    assert sim.get_active_orders("SOLUSDT")["BUY"] is not None
    assert sim.get_active_orders("SOLUSDT")["SELL"] is not None

    sim.emergency_cancel("SOLUSDT")

    orders = sim.get_active_orders("SOLUSDT")
    assert orders["BUY"] is None
    assert orders["SELL"] is None


def test_emergency_cancel_prevents_pending_orders_from_activating() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=100.0))
    sim.on_book(_make_book(0, bids=[(100.0, 5.0)], asks=[(100.1, 5.0)]))

    sim.submit_quotes(
        _make_quotes(0, bid_px=100.0, ask_px=100.1, bid_qty=2.0, ask_qty=2.0)
    )

    assert sim.get_active_orders("SOLUSDT")["BUY"] is None

    sim.emergency_cancel("SOLUSDT")

    # Advance beyond the simulated order activation time.
    sim.advance_time(200 * NS_PER_MS)

    orders = sim.get_active_orders("SOLUSDT")
    assert orders["BUY"] is None
    assert orders["SELL"] is None


def test_emergency_cancel_does_not_affect_other_symbols() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=0.0))

    sim.on_book(_make_book(0, [(100.0, 5.0)], [(100.1, 5.0)], "SOLUSDT"))
    sim.on_book(_make_book(0, [(10.0, 5.0)], [(10.1, 5.0)], "SUIUSDT"))

    sim.submit_quotes(
        _make_quotes(0, 100.0, 100.1, symbol="SOLUSDT")
    )
    sim.submit_quotes(
        _make_quotes(0, 10.0, 10.1, symbol="SUIUSDT")
    )

    sim.emergency_cancel("SOLUSDT")

    sol_orders = sim.get_active_orders("SOLUSDT")
    sui_orders = sim.get_active_orders("SUIUSDT")

    assert sol_orders["BUY"] is None
    assert sol_orders["SELL"] is None

    assert sui_orders["BUY"] is not None
    assert sui_orders["SELL"] is not None


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_replacement_cannot_exceed_position_cap_after_old_order_fills(side) -> None:
    sim = PaperExecutionEngine(
        PaperSimConfig(latency_ms=100, max_position_notional_usd=1000.5)
    )
    sim.on_book(_make_book(0, [(100.0, 5.0)], [(100.1, 5.0)]))

    def quote(ts_ms, qty, px):
        return _make_quotes(
            ts_ms,
            bid_px=px if side == "BUY" else None,
            ask_px=px if side == "SELL" else None,
            bid_qty=qty if side == "BUY" else 0,
            ask_qty=qty if side == "SELL" else 0,
        )

    px = 100.0 if side == "BUY" else 100.1
    through = 99.9 if side == "BUY" else 100.2
    sim.submit_quotes(quote(0, 8, px))
    sim.advance_time(100 * NS_PER_MS)
    sim.on_trade(_make_trade(101, through, 13, side == "BUY"))
    sim.submit_quotes(quote(110, 2, px))
    sim.advance_time(210 * NS_PER_MS)
    sim.submit_quotes(quote(220, 2, px - 0.01 if side == "BUY" else px + 0.01))
    fills = sim.on_trade(_make_trade(250, through, 7, side == "BUY"))
    assert len(fills) == 1
    sim.advance_time(320 * NS_PER_MS)
    assert sim.get_active_orders("SOLUSDT")[side] is None
    assert sim.get_position("SOLUSDT") == pytest.approx(10 if side == "BUY" else -10)


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_fill_rechecks_cap_at_latest_mid(side) -> None:
    sim = PaperExecutionEngine(
        PaperSimConfig(latency_ms=0, max_position_notional_usd=1000.5)
    )
    sim.on_book(_make_book(0, [(100.0, 5.0)], [(100.1, 5.0)]))
    sim.submit_quotes(_make_quotes(
        0, 100.0 if side == "BUY" else None, 100.1 if side == "SELL" else None,
        bid_qty=10, ask_qty=10,
    ))
    sim.on_book(_make_book(1, [(200.0, 5.0)], [(200.1, 5.0)]))
    fills = sim.on_trade(_make_trade(2, 99.9 if side == "BUY" else 100.2, 20, side == "BUY"))
    assert len(fills) == 1
    assert fills[0].qty == pytest.approx(1000.5 / 200.05)
    assert sim.get_active_orders("SOLUSDT")[side] is None


def test_enabled_cap_requires_valid_book_and_positive_limit() -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        PaperExecutionEngine(PaperSimConfig(max_position_notional_usd=0))
    sim = PaperExecutionEngine(
        PaperSimConfig(latency_ms=0, max_position_notional_usd=1000)
    )
    sim.submit_quotes(_make_quotes(0, 100.0, 100.1))
    assert all(order is None for order in sim.get_active_orders("SOLUSDT").values())
