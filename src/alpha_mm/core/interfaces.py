from __future__ import annotations

from typing import Protocol, runtime_checkable

from alpha_mm.core.events import BookSnapshot, FillEvent, SignalState, TargetQuotes, TradeEvent


@runtime_checkable
class AlphaModel(Protocol):
    def on_book(self, book: BookSnapshot) -> SignalState | None:
        ...

    def on_trade(self, trade: TradeEvent) -> SignalState | None:
        ...


@runtime_checkable
class ExecutionEngine(Protocol):
    async def on_book(self, book: BookSnapshot) -> None:
        ...

    async def submit_quotes(
        self,
        quotes: TargetQuotes,
        book: BookSnapshot,
        risk_mode: str = "NORMAL",
    ) -> list[FillEvent]:
        ...

    async def on_trade(
        self,
        trade: TradeEvent,
        book: BookSnapshot | None = None,
    ) -> list[FillEvent]:
        ...

    async def cancel_all(
        self,
        symbol: str,
        ts_local_ns: int,
        risk_mode: str = "NORMAL",
    ) -> None:
        ...

    def get_position(self, symbol: str) -> float:
        ...