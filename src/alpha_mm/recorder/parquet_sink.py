from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_mm.core.events import BookSnapshot, TradeEvent

BOOK_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("ts_exchange_ms", pa.int64()),
        ("ts_local_ns", pa.int64()),
        ("last_update_id", pa.int64()),
        ("mid", pa.float64()),
        ("spread", pa.float64()),
        ("micro_price", pa.float64()),
        ("obi_l1", pa.float64()),
        ("obi_l5", pa.float64()),
        ("risk_mode", pa.string()),
        ("bids_json", pa.string()),
        ("asks_json", pa.string()),
    ]
)

TRADE_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("ts_exchange_ms", pa.int64()),
        ("ts_local_ns", pa.int64()),
        ("agg_trade_id", pa.int64()),
        ("price", pa.float64()),
        ("qty", pa.float64()),
        ("is_buyer_maker", pa.bool_()),
        ("risk_mode", pa.string()),
    ]
)


class ParquetRecorder:
    """Buffered non-blocking Parquet recorder partitioned by UTC date."""

    def __init__(
        self,
        output_dir: str | Path = "data/parquet",
        flush_interval_sec: float = 30.0,
        max_buffer_rows: int = 5000,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.flush_interval_sec = flush_interval_sec
        self.max_buffer_rows = max_buffer_rows
        self._book_rows: list[dict] = []
        self._trade_rows: list[dict] = []
        self._flush_lock = asyncio.Lock()
        self._flush_needed = asyncio.Event()
        self._stop_event = asyncio.Event()
        self.book_rows_written: int = 0
        self.trade_rows_written: int = 0
        self.files_written: int = 0
        self.write_failures: int = 0
        self.last_error: str | None = None

    def record_book(self, snap: BookSnapshot, risk_mode: str = "NORMAL") -> None:
        self._book_rows.append(
            {
                "symbol": snap.symbol,
                "ts_exchange_ms": snap.ts_exchange_ms,
                "ts_local_ns": snap.ts_local_ns,
                "last_update_id": snap.last_update_id,
                "mid": snap.mid,
                "spread": snap.spread,
                "micro_price": snap.micro_price,
                "obi_l1": snap.obi_l1,
                "obi_l5": snap.obi_l5,
                "risk_mode": risk_mode,
                "bids_json": json.dumps(snap.bids),
                "asks_json": json.dumps(snap.asks),
            }
        )
        if len(self._book_rows) >= self.max_buffer_rows:
            self._flush_needed.set()

    def record_trade(self, trade: TradeEvent, risk_mode: str = "NORMAL") -> None:
        self._trade_rows.append(
            {
                "symbol": trade.symbol,
                "ts_exchange_ms": trade.ts_exchange_ms,
                "ts_local_ns": trade.ts_local_ns,
                "agg_trade_id": trade.agg_trade_id,
                "price": trade.price,
                "qty": trade.qty,
                "is_buyer_maker": trade.is_buyer_maker,
                "risk_mode": risk_mode,
            }
        )
        if len(self._trade_rows) >= self.max_buffer_rows:
            self._flush_needed.set()

    @staticmethod
    def _utc_day_str() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _write_batch_sync(self, book_batch: list[dict], trade_batch: list[dict]) -> tuple[int, int, int]:
        day_str = self._utc_day_str()
        stamp_ms = time.time_ns()
        files = 0

        if book_batch:
            book_dir = self.output_dir / "books" / f"date={day_str}"
            book_dir.mkdir(parents=True, exist_ok=True)
            table = pa.Table.from_pylist(book_batch, schema=BOOK_SCHEMA)
            pq.write_table(table, book_dir / f"books_{stamp_ms}.parquet", compression="zstd")
            files += 1

        if trade_batch:
            trade_dir = self.output_dir / "trades" / f"date={day_str}"
            trade_dir.mkdir(parents=True, exist_ok=True)
            table = pa.Table.from_pylist(trade_batch, schema=TRADE_SCHEMA)
            pq.write_table(table, trade_dir / f"trades_{stamp_ms}.parquet", compression="zstd")
            files += 1

        return len(book_batch), len(trade_batch), files

    async def flush(self) -> None:
        async with self._flush_lock:
            self._flush_needed.clear()
            if not self._book_rows and not self._trade_rows:
                return
            book_batch = self._book_rows
            trade_batch = self._trade_rows
            self._book_rows = []
            self._trade_rows = []

            try:
                b_cnt, t_cnt, f_cnt = await asyncio.to_thread(
                    self._write_batch_sync, book_batch, trade_batch
                )
            except Exception as exc:
                # Restore failed data ahead of rows collected while the write was in flight.
                self._book_rows = book_batch + self._book_rows
                self._trade_rows = trade_batch + self._trade_rows
                self.write_failures += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                self._flush_needed.set()
                raise
            self.last_error = None
            self.book_rows_written += b_cnt
            self.trade_rows_written += t_cnt
            self.files_written += f_cnt

    async def run(self) -> None:
        while not self._stop_event.is_set():
            wait_flush = asyncio.create_task(self._flush_needed.wait())
            wait_stop = asyncio.create_task(self._stop_event.wait())
            _, pending = await asyncio.wait(
                [wait_flush, wait_stop],
                timeout=self.flush_interval_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            try:
                await self.flush()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Keep the restored batch and retry on the next interval.
                await asyncio.sleep(min(max(self.flush_interval_sec, 1.0), 30.0))

    async def close(self) -> None:
        self._stop_event.set()
        await self.flush()