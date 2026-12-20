from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asyncio
from pathlib import Path

from scripts.run_live_paper import LivePaperRunner


class FakeExecutionEngine:
    def __init__(self):
        self.cancelled = []

    def emergency_cancel(self, symbol):
        self.cancelled.append(symbol)


def make_runner():
    runner = LivePaperRunner(
        cfg={"symbols": ["SOLUSDT"]},
        macro_cfg_path=Path("config/macro.yaml"),
        mock_mode=True,
    )
    runner.exec_engine = FakeExecutionEngine()
    return runner


def test_resyncing_depth_clears_book_and_cancels_orders():
    runner = make_runner()
    runner._last_books["SOLUSDT"] = object()

    asyncio.run(runner._on_feed_status("SOLUSDT", "depth", "RESYNCING"))

    assert runner._last_books.get("SOLUSDT") is None
    assert runner.exec_engine.cancelled == ["SOLUSDT"]
    assert runner.store.to_payload()["symbols"]["SOLUSDT"]["feed_status"] == "RESYNCING"


def test_disconnected_trade_feed_cancels_orders():
    runner = make_runner()

    asyncio.run(runner._on_feed_status("SOLUSDT", "depth", "SYNCED"))
    asyncio.run(runner._on_feed_status("SOLUSDT", "trade", "DISCONNECTED"))

    assert runner.exec_engine.cancelled[-1] == "SOLUSDT"
    assert runner.store.to_payload()["symbols"]["SOLUSDT"]["feed_status"] == "DISCONNECTED"


def test_trading_health_requires_both_feeds():
    runner = make_runner()

    asyncio.run(runner._on_feed_status("SOLUSDT", "depth", "SYNCED"))

    assert runner.store.to_payload()["symbols"]["SOLUSDT"]["feed_status"] != "SYNCED"

    cancellations_before_healthy = len(runner.exec_engine.cancelled)

    asyncio.run(runner._on_feed_status("SOLUSDT", "trade", "CONNECTED"))

    assert runner.store.to_payload()["symbols"]["SOLUSDT"]["feed_status"] == "SYNCED"
    assert len(runner.exec_engine.cancelled) == cancellations_before_healthy


def test_reconnected_trade_feed_restores_health_only_with_synced_depth():
    runner = make_runner()

    asyncio.run(runner._on_feed_status("SOLUSDT", "depth", "SYNCED"))
    asyncio.run(runner._on_feed_status("SOLUSDT", "trade", "DISCONNECTED"))

    assert runner.store.to_payload()["symbols"]["SOLUSDT"]["feed_status"] == "DISCONNECTED"

    asyncio.run(runner._on_feed_status("SOLUSDT", "trade", "CONNECTED"))

    assert runner.store.to_payload()["symbols"]["SOLUSDT"]["feed_status"] == "SYNCED"
