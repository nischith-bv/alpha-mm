import pytest

from alpha_mm.core.events import FillEvent
from alpha_mm.strategy.quoter import QuoterConfig
from scripts.study_inventory import InventoryRun


def test_fifo_holding_time_tracks_partial_closes():
    run = InventoryRun(QuoterConfig(), None)
    run.on_fill(FillEvent("SOLUSDT", "1", "BUY", 100, 2, 0.04, 100, 0, "NORMAL", 0))
    run.on_fill(FillEvent("SOLUSDT", "2", "SELL", 110, 1, 0.022, 110, 0, "NORMAL", 10_000_000_000))
    assert run.closed_weight == pytest.approx(100)
    assert run.hold_seconds_weighted / run.closed_weight == pytest.approx(10)
    assert run.lots["SOLUSDT"][0][1] == pytest.approx(1)


def test_inventory_study_rejects_negative_skew():
    with pytest.raises(ValueError, match="Inventory skew"):
        InventoryRun(QuoterConfig(), -1)
