from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import logging
import time

import aiohttp
import websockets

from alpha_mm.core.events import BookSnapshot, TradeEvent
from alpha_mm.feeds.orderbook import LocalOrderBook, SequenceGapError

logger = logging.getLogger(__name__)

PUBLIC_STREAM_BASE = "wss://fstream.binance.com/public/stream"
MARKET_STREAM_BASE = "wss://fstream.binance.com/market/stream"
REST_DEPTH_URL = "https://fapi.binance.com/fapi/v1/depth"


class BinanceMarketFeed:
    """Split /public (L2 depth) + /market (aggTrade) USD-M Futures WebSocket manager."""

    def __init__(
        self,
        symbols: list[str],
        on_book: Callable[[BookSnapshot], Awaitable[None] | None],
        on_trade: Callable[[TradeEvent], Awaitable[None] | None],
        depth_speed: str = "100ms",
        snapshot_limit: int = 1000,
        top_n: int = 20,
        on_status: Callable[[str, str, str | None], Awaitable[None] | None] | None = None,
    ) -> None:
        self.symbols = [s.upper() for s in symbols]
        self.on_book = on_book
        self.on_trade = on_trade
        self.on_status = on_status
        self.depth_speed = depth_speed
        self.snapshot_limit = snapshot_limit
        self.books: dict[str, LocalOrderBook] = {
            sym: LocalOrderBook(sym, top_n=top_n) for sym in self.symbols
        }
        self._stop_event = asyncio.Event()
        self._resync_tasks: dict[str, asyncio.Task[None]] = {}

    def stop(self) -> None:
        self._stop_event.set()

    def _public_url(self) -> str:
        streams = "/".join(f"{s.lower()}@depth@{self.depth_speed}" for s in self.symbols)
        return f"{PUBLIC_STREAM_BASE}?streams={streams}"

    def _market_url(self) -> str:
        streams = "/".join(f"{s.lower()}@aggTrade" for s in self.symbols)
        return f"{MARKET_STREAM_BASE}?streams={streams}"

    async def _emit_book(self, snap: BookSnapshot) -> None:
        res = self.on_book(snap)
        if asyncio.iscoroutine(res):
            await res

    async def _emit_trade(self, trade: TradeEvent) -> None:
        res = self.on_trade(trade)
        if asyncio.iscoroutine(res):
            await res
    async def _emit_status(
        self,
        symbol: str,
        component: str,
        status: str,
    ) -> None:
        if self.on_status is None:
            return

        res = self.on_status(symbol, component, status)
        if asyncio.iscoroutine(res):
            await res

    def _schedule_resync(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        delay_sec: float = 0.25,
    ) -> None:
        existing = self._resync_tasks.get(symbol)
        if existing is not None and not existing.done():
            return
        self._resync_tasks[symbol] = asyncio.create_task(
            self._sync_symbol_snapshot(session, symbol, delay_sec=delay_sec),
            name=f"resync-{symbol}",
        )

    async def _cancel_resync_tasks(self) -> None:
        tasks = [t for t in self._resync_tasks.values() if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._resync_tasks.clear()

    async def _sync_symbol_snapshot(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        delay_sec: float = 0.25,
    ) -> None:
        """Keep retrying until synced or stopped; transient REST failures must not strand a symbol."""
        book = self.books[symbol]
        url = f"{REST_DEPTH_URL}?symbol={symbol}&limit={self.snapshot_limit}"
        attempt = 0

        while not self._stop_event.is_set():
            attempt += 1
            backoff = delay_sec if attempt == 1 else min(delay_sec * (2 ** min(attempt - 1, 6)), 30.0)
            await asyncio.sleep(backoff)
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    resp.raise_for_status()
                    payload = await resp.json()

                snaps = book.apply_snapshot(payload)
                book.resync_count += 1
                if book.synced:
                    await self._emit_status(symbol, "depth", "SYNCED")
                else:
                    await self._emit_status(symbol, "depth", "RESYNCING")
                logger.info(
                    "Synced %s snapshot (lastUpdateId=%s, replayed=%d, synced=%s)",
                    symbol,
                    payload.get("lastUpdateId"),
                    len(snaps),
                    book.synced,
                )
                for snap in snaps:
                    await self._emit_book(snap)
                return
            except SequenceGapError as exc:
                logger.warning("Snapshot sync retry %d for %s: %s", attempt, symbol, exc)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("REST depth fetch failed (attempt %d) for %s: %s", attempt, symbol, exc)

        logger.info("Snapshot synchronisation stopped for %s", symbol)

    async def _run_public_loop(self, session: aiohttp.ClientSession) -> None:
        backoff = 0.5
        url = self._public_url()
        while not self._stop_event.is_set():
            try:
                for sym in self.symbols:
                    self.books[sym].reset()

                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=4096) as ws:
                    for sym in self.symbols:
                        await self._emit_status(sym, "depth", "RESYNCING")
                    logger.info("Connected /public depth stream: %s", url)
                    backoff = 0.5
                    for sym in self.symbols:
                        self._schedule_resync(session, sym, delay_sec=0.25)

                    try:
                        async for raw_msg in ws:
                            if self._stop_event.is_set():
                                break
                            msg = json.loads(raw_msg)
                            data = msg.get("data", msg)
                            if data.get("e") != "depthUpdate":
                                continue

                            sym = str(data.get("s", "")).upper()
                            book = self.books.get(sym)
                            if book is None:
                                continue

                            try:
                                snap = book.apply_live_update(data)
                                if snap is not None:
                                    if book.synced:
                                        await self._emit_status(sym, "depth", "SYNCED")
                                    await self._emit_book(snap)
                            except SequenceGapError as exc:
                                await self._emit_status(sym, "depth", "RESYNCING")
                                logger.warning("Triggering non-blocking resync for %s: %s", sym, exc)
                                self._schedule_resync(session, sym, delay_sec=0.25)
                    finally:
                        await self._cancel_resync_tasks()
            except asyncio.CancelledError:
                await self._cancel_resync_tasks()
                break
            except Exception as exc:
                await self._cancel_resync_tasks()
                if self._stop_event.is_set():
                    break
                for sym in self.symbols:
                    await self._emit_status(sym, "depth", "DISCONNECTED")
                logger.warning("Public WS disconnected (%s); reconnecting in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 15.0)

    async def _run_market_loop(self) -> None:
        backoff = 0.5
        url = self._market_url()
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=4096) as ws:
                    logger.info("Connected /market aggTrade stream: %s", url)
                    for sym in self.symbols:
                        await self._emit_status(sym, "trade", "CONNECTED")
                    backoff = 0.5
                    async for raw_msg in ws:
                        if self._stop_event.is_set():
                            break
                        ts_local_ns = time.time_ns()
                        msg = json.loads(raw_msg)
                        data = msg.get("data", msg)
                        if data.get("e") != "aggTrade":
                            continue

                        # Binance aggTrade 'm': True -> buyer is maker -> aggressive SELL hit resting bid
                        trade = TradeEvent(
                            symbol=str(data["s"]).upper(),
                            ts_exchange_ms=int(data["T"]),
                            ts_local_ns=ts_local_ns,
                            agg_trade_id=int(data["a"]),
                            price=float(data["p"]),
                            qty=float(data["q"]),
                            is_buyer_maker=bool(data["m"]),
                        )
                        await self._emit_trade(trade)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                for sym in self.symbols:
                    await self._emit_status(sym, "trade", "DISCONNECTED")
                logger.warning("Market WS disconnected (%s); reconnecting in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 15.0)

    async def run(self) -> None:
        async with aiohttp.ClientSession() as session:
            public_task = asyncio.create_task(self._run_public_loop(session), name="binance-public-ws")
            market_task = asyncio.create_task(self._run_market_loop(), name="binance-market-ws")
            stop_task = asyncio.create_task(self._stop_event.wait(), name="binance-stop-wait")

            done, pending = await asyncio.wait(
                [public_task, market_task, stop_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if not task.cancelled() and task.exception() is not None:
                    raise task.exception()
