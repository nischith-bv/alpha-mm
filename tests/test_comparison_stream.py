import json

import pyarrow as pa
import pyarrow.parquet as pq

from types import SimpleNamespace

from scripts.compare_paper_execution import ForecastDiagnostics, read_events


def test_stream_merges_overlapping_files_and_prioritizes_books(tmp_path):
    (tmp_path / "books").mkdir()
    (tmp_path / "trades").mkdir()

    def book(ts):
        return {
            "symbol": "SOLUSDT", "ts_local_ns": ts, "ts_exchange_ms": 0,
            "last_update_id": ts, "mid": 100.0, "spread": 0.2,
            "micro_price": 100.0, "obi_l1": 0.0, "obi_l5": 0.0,
            "bids_json": json.dumps([[99.9, 1]]),
            "asks_json": json.dumps([[100.1, 1]]),
        }

    pq.write_table(pa.Table.from_pylist([book(1), book(5)]), tmp_path / "books" / "a.parquet")
    pq.write_table(pa.Table.from_pylist([book(3)]), tmp_path / "books" / "b.parquet")
    pq.write_table(pa.Table.from_pylist([{
        "symbol": "SOLUSDT", "ts_local_ns": 3, "ts_exchange_ms": 0,
        "agg_trade_id": 1, "price": 100.0, "qty": 1.0, "is_buyer_maker": True,
    }]), tmp_path / "trades" / "a.parquet")
    assert [(ts, priority) for ts, priority, _ in read_events(tmp_path, 2, 6)] == [
        (3, 0), (3, 1), (5, 0)
    ]


def test_forecast_diagnostics_scores_future_mids():
    diagnostics = ForecastDiagnostics()
    signal = SimpleNamespace(alpha_hat=0.01)
    for second in range(4):
        snapshot = SimpleNamespace(
            symbol="SOLUSDT", ts_local_ns=second * 1_000_000_000, mid=100 + second
        )
        diagnostics.on_book(snapshot, signal, 0)
    stats = diagnostics.summary()["SOLUSDT:1s"]
    assert stats["samples"] == 3
    assert stats["same_sign_fraction"] == 1
    assert stats["mse_bps_squared"] < stats["zero_forecast_mse"]
