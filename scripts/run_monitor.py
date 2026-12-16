from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
import time

from dotenv import load_dotenv
import yaml

from alpha_mm.core.events import BookSnapshot, TradeEvent
from alpha_mm.feeds.binance_ws import BinanceMarketFeed
from alpha_mm.recorder.parquet_sink import ParquetRecorder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("run_monitor")


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


async def main(
    config_path: Path,
    duration_sec: int | None,
    simulate_gap_after: int | None,
) -> None:
    load_dotenv()
    cfg = load_config(config_path)

    symbols: list[str] = [s.upper() for s in cfg["symbols"]]
    book_cfg = cfg["book"]
    rec_cfg = cfg["recorder"]

    recorder = ParquetRecorder(
        output_dir=rec_cfg["output_dir"],
        flush_interval_sec=float(rec_cfg["flush_interval_sec"]),
        max_buffer_rows=int(rec_cfg["max_buffer_rows"]),
    )

    latest_books: dict[str, BookSnapshot] = {}
    trade_counts: dict[str, int] = {s: 0 for s in symbols}
    buy_aggr_counts: dict[str, int] = {s: 0 for s in symbols}
    sell_aggr_counts: dict[str, int] = {s: 0 for s in symbols}

    def on_book(snap: BookSnapshot) -> None:
        latest_books[snap.symbol] = snap
        recorder.record_book(snap)

    def on_trade(trade: TradeEvent) -> None:
        sym = trade.symbol
        trade_counts[sym] = trade_counts.get(sym, 0) + 1
        if trade.is_buyer_maker:
            sell_aggr_counts[sym] = sell_aggr_counts.get(sym, 0) + 1
        else:
            buy_aggr_counts[sym] = buy_aggr_counts.get(sym, 0) + 1
        recorder.record_trade(trade)

    feed = BinanceMarketFeed(
        symbols=symbols,
        on_book=on_book,
        on_trade=on_trade,
        depth_speed=str(book_cfg.get("depth_speed", "100ms")),
        snapshot_limit=int(book_cfg.get("snapshot_limit", 1000)),
        top_n=int(book_cfg.get("top_n_levels", 20)),
    )

    async def telemetry_loop() -> None:
        prev_trades = {s: 0 for s in symbols}
        t0 = time.monotonic()
        while True:
            await asyncio.sleep(5.0)
            elapsed = time.monotonic() - t0
            for sym in symbols:
                snap = latest_books.get(sym)
                cur_t = trade_counts.get(sym, 0)
                tps = (cur_t - prev_trades.get(sym, 0)) / 5.0
                prev_trades[sym] = cur_t
                book = feed.books[sym]
                if snap is not None:
                    spread_bps = (snap.spread / snap.mid) * 10_000.0 if snap.mid > 0 else 0.0
                    logger.info(
                        "[%4.0fs] %-7s | mid=%9.4f spr=%.4f (%.2fbps) micro=%9.4f obi1=%+.3f obi5=%+.3f tps=%5.1f/s (B:%d/S:%d) gaps=%d resyncs=%d",
                        elapsed,
                        sym,
                        snap.mid,
                        snap.spread,
                        spread_bps,
                        snap.micro_price,
                        snap.obi_l1,
                        snap.obi_l5,
                        tps,
                        buy_aggr_counts[sym],
                        sell_aggr_counts[sym],
                        book.gap_count,
                        book.resync_count,
                    )
                else:
                    logger.info("[%4.0fs] %-7s | waiting for initial sync...", elapsed, sym)

            logger.info(
                "Parquet flushed -> books=%d trades=%d files=%d (buffered: b=%d t=%d)",
                recorder.book_rows_written,
                recorder.trade_rows_written,
                recorder.files_written,
                len(recorder._book_rows),
                len(recorder._trade_rows),
            )

    async def forced_gap_injector() -> None:
        if simulate_gap_after is None:
            return
        await asyncio.sleep(simulate_gap_after)
        target = symbols[0]
        logger.warning("SIMULATING SEQUENCE GAP on %s to verify auto-resync...", target)
        feed.books[target].force_sequence_mismatch()

    feed_task = asyncio.create_task(feed.run(), name="feed")
    rec_task = asyncio.create_task(recorder.run(), name="recorder")
    tel_task = asyncio.create_task(telemetry_loop(), name="telemetry")
    gap_task = asyncio.create_task(forced_gap_injector(), name="gap-injector")

    try:
        if duration_sec is not None:
            await asyncio.sleep(duration_sec)
            logger.info("Reached duration=%ds; shutting down cleanly...", duration_sec)
            feed.stop()
        await feed_task
    except asyncio.CancelledError:
        pass
    finally:
        feed.stop()
        for t in (gap_task, tel_task, feed_task):
            t.cancel()
        await asyncio.gather(gap_task, tel_task, feed_task, return_exceptions=True)
        await recorder.close()
        rec_task.cancel()
        await asyncio.gather(rec_task, return_exceptions=True)
        logger.info(
            "Shutdown complete -> total Parquet rows written: books=%d, trades=%d, files=%d",
            recorder.book_rows_written,
            recorder.trade_rows_written,
            recorder.files_written,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Night 1 live L2 monitor & Parquet recorder")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--duration", type=int, default=None, help="Run duration in seconds")
    parser.add_argument(
        "--simulate-gap-after",
        type=int,
        default=None,
        help="Optional seconds after start to force a sequence gap on symbol[0] to test auto-resync",
    )
    args = parser.parse_args()
    try:
        asyncio.run(main(args.config, args.duration, args.simulate_gap_after))
    except KeyboardInterrupt:
        pass