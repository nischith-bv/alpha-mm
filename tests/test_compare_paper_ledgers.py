import pytest

from alpha_mm.analytics.markouts import MarkoutTracker
from alpha_mm.core.events import FillEvent
from scripts.compare_paper_ledgers import report


def test_report_compares_snapshot_deltas_and_fills(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with MarkoutTracker(path) as tracker:
        tracker.on_mid("SOLUSDT", 100, 1_000_000_000)
        tracker.record_snapshot("SOLUSDT", 1_000_000_000)
        tracker.on_fill(FillEvent("SOLUSDT", "1", "BUY", 99, 1, 0.02, 100, 0, "NORMAL", 2_000_000_000))
        tracker.on_mid("SOLUSDT", 98, 3_000_000_000)
        tracker.record_snapshot("SOLUSDT", 3_000_000_000)
    result = report(path, 1_000_000_000, 3_000_000_000)
    assert result["net_pnl"] == pytest.approx(-1.02)
    assert result["spread_pnl"] == pytest.approx(1)
    assert result["inventory_pnl"] == pytest.approx(-2)
    assert result["fills"] == 1
    assert result["turnover"] == pytest.approx(99)
    assert result["snapshot_max_drawdown"] == pytest.approx(1.02)


def test_report_rejects_missing_coverage(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with MarkoutTracker(path) as tracker:
        tracker.record_snapshot("SOLUSDT", 1)
    with pytest.raises(ValueError, match="snapshots"):
        report(path, 2, 3)
