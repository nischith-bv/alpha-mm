from __future__ import annotations

from typing import Protocol

from alpha_mm.core.events import BookSnapshot, FillEvent, SignalState, TargetQuotes, TradeEvent


class AlphaModel(Protocol):
    def on_book(self, book: BookSnapshot) -> SignalState | None:
        ...

    def on_trade(self, trade: TradeEvent) -> SignalState | None:
        ...


class ExecutionEngine(Protocol):
    async def submit_quotes(self, quotes: TargetQuotes, book: BookSnapshot) -> list[FillEvent]:
        ...

    async def on_trade(self, trade: TradeEvent, book: BookSnapshot | None) -> list[FillEvent]:
        ...