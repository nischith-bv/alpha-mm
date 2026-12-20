import pyarrow as pa
import pyarrow.parquet as pq

from alpha_mm.analytics.markouts import MarkoutTracker
from alpha_mm.core.events import FillEvent
from scripts.analyze_market_audit import analyze


def test_market_audit_matches_trade_and_flags_excess(tmp_path):
    ledger = tmp_path / "ledger.sqlite3"
    with MarkoutTracker(ledger) as tracker:
        tracker.on_fill(FillEvent("SOLUSDT", "1", "BUY", 100, 3, 0.06, 101, 0, "NORMAL", 10))
    market = tmp_path / "market"
    (market / "books").mkdir(parents=True)
    (market / "trades").mkdir()
    pq.write_table(pa.Table.from_pylist([
        {"symbol": "SOLUSDT", "ts_local_ns": 9, "mid": 101.0}
    ]), market / "books" / "b.parquet")
    pq.write_table(pa.Table.from_pylist([
        {"symbol": "SOLUSDT", "ts_local_ns": 10, "price": 99.0, "qty": 0.5, "is_buyer_maker": False}
    ]), market / "trades" / "t.parquet")
    result = analyze(ledger, market, 0)["SOLUSDT"]
    assert result["fill_types"]["through"] == 1
    assert result["wrong_aggressor"] == 1
    assert result["fill_qty_exceeds_trade_qty"] == 1
