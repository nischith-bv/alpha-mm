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


def test_print_through_sweeps_full_remaining_qty() -> None:
    sim = PaperExecutionEngine(PaperSimConfig(latency_ms=0.0))
    sim.on_book(_make_book(0, bids=[(100.0, 500.0)], asks=[(100.2, 500.0)]))
    sim.submit_quotes(_make_quotes(0, bid_px=100.0, ask_px=100.2, bid_qty=3.0, ask_qty=3.0))

    # Trade prints strictly below our 100.0 bid -> full sweep at our limit price 100.0
    fills = sim.on_trade(_make_trade(10, price=99.9, qty=0.5, is_buyer_maker=True))
    assert len(fills) == 1
    assert fills[0].price == pytest.approx(100.0)
    assert fills[0].qty == pytest.approx(3.0)
    assert sim.get_active_orders("SOLUSDT")["BUY"] is None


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