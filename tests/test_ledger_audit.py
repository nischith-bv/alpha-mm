import sqlite3

import pytest

from alpha_mm.analytics.markouts import MarkoutTracker
from alpha_mm.core.events import FillEvent
from scripts.audit_paper_ledger import audit_ledger


def test_ledger_audit_reconciles_cash_and_inventory(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    with MarkoutTracker(path) as tracker:
        tracker.on_fill(FillEvent("SOLUSDT", "1", "BUY", 99, 2, 0.04, 100, 0, "NORMAL", 1))
        tracker.on_mid("SOLUSDT", 98, 2)
        tracker.record_snapshot("SOLUSDT", 2)
    report = audit_ledger(path)
    sol = report["symbols"]["SOLUSDT"]
    assert sol["spread_pnl"] == pytest.approx(2)
    assert sol["inventory_pnl"] == pytest.approx(-4)
    assert sol["net_pnl"] == pytest.approx(-2.04)
    assert sol["reconstructed_mtm"] == pytest.approx(-2.04)
    assert sol["reconciliation_difference"] == pytest.approx(0)
    assert report["portfolio_snapshot_max_drawdown"] == pytest.approx(2.04)
    assert report["warnings"] == []


def test_audit_does_not_create_missing_database(tmp_path):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        audit_ledger(path)
    assert not path.exists()
