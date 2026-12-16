from __future__ import annotations

import pytest

from alpha_mm.feeds.orderbook import LocalOrderBook, SequenceGapError


def test_snapshot_sync_discards_stale_bridges_and_deletes_zero_qty() -> None:
    book = LocalOrderBook("SOLUSDT", top_n=5)
    book.buffer_update({"E": 1000, "U": 90, "u": 99, "pu": 89, "b": [["150.00", "10.0"]], "a": []})
    book.buffer_update(
        {"E": 1001, "U": 100, "u": 105, "pu": 99, "b": [["150.10", "20.0"]], "a": [["150.20", "15.0"]]}
    )
    book.buffer_update(
        {"E": 1002, "U": 106, "u": 110, "pu": 105, "b": [["150.10", "0.0"]], "a": [["999.00", "0.0"]]}
    )

    snaps = book.apply_snapshot(
        {
            "lastUpdateId": 100,
            "bids": [["150.00", "10.0"], ["149.90", "5.0"]],
            "asks": [["150.20", "15.0"], ["150.30", "8.0"]],
        }
    )

    assert book.synced is True
    assert book.last_update_id == 110
    assert len(snaps) == 2
    assert snaps[-1].bids[0] == (150.0, 10.0)
    assert snaps[-1].asks[0] == (150.2, 15.0)


def test_snapshot_loaded_before_bridge_arrives_live() -> None:
    book = LocalOrderBook("SUIUSDT", top_n=5)
    snaps = book.apply_snapshot(
        {
            "lastUpdateId": 500,
            "bids": [["2.0000", "100.0"]],
            "asks": [["2.0010", "100.0"]],
        }
    )
    assert snaps == []
    assert book.synced is False

    assert book.apply_live_update({"E": 1999, "U": 495, "u": 499, "pu": 494, "b": [], "a": []}) is None

    bridged = book.apply_live_update(
        {"E": 2000, "U": 501, "u": 505, "pu": 500, "b": [["2.0000", "120.0"]], "a": []}
    )
    assert bridged is not None
    assert book.synced is True
    assert bridged.bids[0] == (2.0, 120.0)


def test_stale_snapshot_raises_and_preserves_diff_in_buffer() -> None:
    book = LocalOrderBook("SOLUSDT")
    book.buffer_update({"E": 1005, "U": 205, "u": 210, "pu": 204, "b": [["150.00", "5.0"]], "a": []})

    with pytest.raises(SequenceGapError):
        book.apply_snapshot(
            {
                "lastUpdateId": 100,
                "bids": [["150.00", "10.0"]],
                "asks": [["150.10", "10.0"]],
            }
        )

    assert book.synced is False
    assert book.gap_count == 0


def test_live_sequence_gap_raises_increments_and_resets() -> None:
    book = LocalOrderBook("SUIUSDT")
    book.apply_snapshot(
        {
            "lastUpdateId": 500,
            "bids": [["2.0000", "100.0"]],
            "asks": [["2.0010", "100.0"]],
        }
    )
    first = book.apply_live_update(
        {"E": 2000, "U": 501, "u": 505, "pu": 500, "b": [["2.0000", "120.0"]], "a": []}
    )
    assert first is not None
    assert book.synced is True

    with pytest.raises(SequenceGapError):
        book.apply_live_update(
            {"E": 2001, "U": 510, "u": 515, "pu": 509, "b": [["2.0000", "90.0"]], "a": []}
        )

    assert book.synced is False
    assert book.gap_count == 1


def test_microstructure_metrics_math() -> None:
    book = LocalOrderBook("SOLUSDT", top_n=5)
    book.apply_snapshot(
        {
            "lastUpdateId": 10,
            "bids": [["100.0", "30.0"], ["99.9", "20.0"]],
            "asks": [["100.2", "10.0"], ["100.3", "40.0"]],
        }
    )
    snap = book.apply_live_update(
        {"E": 100, "U": 10, "u": 12, "pu": 9, "b": [], "a": []}
    )
    assert snap is not None
    assert snap.mid == pytest.approx(100.1)
    assert snap.spread == pytest.approx(0.2)
    assert snap.obi_l1 == pytest.approx(0.5)
    assert snap.micro_price == pytest.approx(100.15)
    assert snap.obi_l5 == pytest.approx(0.0)