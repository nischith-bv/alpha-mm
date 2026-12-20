import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from alpha_mm.analytics.markouts import MarkoutTracker
from alpha_mm.core.events import BookSnapshot, FillEvent, TargetQuotes, TradeEvent
from alpha_mm.execution.paper_sim import AsyncPaperExecutionEngine, PaperSimConfig, NS_PER_MS
from alpha_mm.signals.alpha import LinearMicrostructureAlpha
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter, QuoterConfig
from scripts.run_live_paper import LivePaperRunner


def book(symbol, ts_ms=0, mid=100.0):
    return BookSnapshot(
        symbol, ts_ms, ts_ms * NS_PER_MS, ts_ms, [(mid - 0.1, 1)],
        [(mid + 0.1, 1)], mid, 0.2, mid, 0, 0,
    )


def quote(symbol, ts_ms):
    return TargetQuotes(symbol, ts_ms * NS_PER_MS, 99.9, 100.1, 1, 1, 100, "test")


def runner_with_risk(latency_ms=100, maker_fee=0.0002):
    runner = LivePaperRunner(
        {"symbols": ["SOLUSDT", "SUIUSDT"]}, Path("config/macro_events.yaml")
    )
    runner.quoter = AvellanedaStoikovQuoter(QuoterConfig(max_drawdown_usd=10))
    runner.exec_engine = AsyncPaperExecutionEngine(
        PaperSimConfig(latency_ms=latency_ms, maker_fee=maker_fee)
    )
    runner.markouts = MarkoutTracker()
    runner.alpha_model = LinearMicrostructureAlpha()
    runner.ws_feed = SimpleNamespace(books={
        s: SimpleNamespace(synced=True) for s in runner.symbols
    })
    return runner


def test_portfolio_breach_cancels_all_active_and_pending_orders():
    async def run():
        runner = runner_with_risk()
        try:
            engine = runner.exec_engine
            for symbol in runner.symbols:
                snapshot = book(symbol)
                await engine.on_book(snapshot)
                await engine.submit_quotes(quote(symbol, 0), snapshot)
            engine.engine.advance_time(100 * NS_PER_MS)
            # A replacement is in flight when the risk limit is breached.
            snapshot = book("SUIUSDT", 110)
            replacement = TargetQuotes("SUIUSDT", 110 * NS_PER_MS, 99.8, 100.2, 1, 1, 100, "test")
            await engine.submit_quotes(replacement, snapshot)
            assert not await runner._check_portfolio_drawdown(110 * NS_PER_MS)
            runner.markouts.on_fill(FillEvent("SOLUSDT", "a", "BUY", 100, 1, 0, 100, 0, "NORMAL", 0))
            runner.markouts.on_mid("SOLUSDT", 120, 120 * NS_PER_MS)
            assert not await runner._check_portfolio_drawdown(120 * NS_PER_MS)
            runner.markouts.on_mid("SOLUSDT", 109, 130 * NS_PER_MS)
            assert await runner._check_portfolio_drawdown(130 * NS_PER_MS)
            assert runner.quoter.peak_pnl == pytest.approx(20)
            assert runner.quoter.drawdown == pytest.approx(11)
            assert engine.get_active_orders("SOLUSDT")["BUY"] is not None
            engine.engine.advance_time(230 * NS_PER_MS)
            for symbol in runner.symbols:
                assert all(o is None for o in engine.get_active_orders(symbol).values())
                assert runner.store.to_payload()["symbols"][symbol]["quotes"]["reason"] == "KILL_SWITCH_DRAWDOWN"
            runner.markouts.on_mid("SOLUSDT", 125, 240 * NS_PER_MS)
            assert await runner._check_portfolio_drawdown(240 * NS_PER_MS)
            assert runner.store.to_payload()["portfolio_risk"]["kill_switch_tripped"]
        finally:
            runner.markouts.close()

    asyncio.run(run())


def test_fill_breach_latches_and_prevents_further_quotes():
    async def run():
        runner = runner_with_risk(latency_ms=0, maker_fee=0.2)
        try:
            for symbol in runner.symbols:
                snapshot = book(symbol)
                runner._last_books[symbol] = snapshot
                runner._feed_components[symbol] = {"depth": "SYNCED", "trade": "CONNECTED"}
                runner.store.update_feed_status(symbol, "SYNCED")
                runner.markouts.on_book(snapshot)
                await runner.exec_engine.on_book(snapshot)
            # Place inside the spread for zero estimated queue ahead.
            snapshot = runner._last_books["SOLUSDT"]
            target = TargetQuotes("SOLUSDT", 0, 100, None, 1, 0, 100, "test")
            await runner.exec_engine.submit_quotes(target, snapshot)
            await runner._on_trade(TradeEvent("SOLUSDT", 1, NS_PER_MS, 1, 100, 1, True))
            assert runner.quoter.kill_switch_tripped
            await runner._on_book(book("SUIUSDT", 2))
            assert all(o is None for o in runner.exec_engine.get_active_orders("SUIUSDT").values())
            assert runner.store.to_payload()["portfolio_risk"]["kill_switch_tripped"]
        finally:
            runner.markouts.close()

    asyncio.run(run())


def test_nonfinite_pnl_latches_until_explicit_reset():
    quoter = AvellanedaStoikovQuoter()
    assert quoter.check_drawdown(float("nan"))
    assert quoter.check_drawdown(100)
    quoter.reset_kill_switch()
    assert not quoter.check_drawdown(0)


def test_drawdown_uses_combined_symbol_marks_and_trips_at_boundary():
    async def run():
        runner = runner_with_risk(latency_ms=0)
        try:
            for symbol in runner.symbols:
                runner.markouts.on_fill(FillEvent(
                    symbol, symbol, "BUY", 100, 1, 0, 100, 0, "NORMAL", 0
                ))
            runner.markouts.on_mid("SOLUSDT", 115, NS_PER_MS)
            runner.markouts.on_mid("SUIUSDT", 105, NS_PER_MS)
            assert not await runner._check_portfolio_drawdown(NS_PER_MS)
            runner.markouts.on_mid("SOLUSDT", 105, 2 * NS_PER_MS)
            assert await runner._check_portfolio_drawdown(2 * NS_PER_MS)
            assert runner.quoter.peak_pnl == pytest.approx(20)
            assert runner.quoter.drawdown == pytest.approx(10)
        finally:
            runner.markouts.close()

    asyncio.run(run())
