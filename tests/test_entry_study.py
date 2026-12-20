import pytest

from alpha_mm.core.events import BookSnapshot, FillEvent, SignalState
from alpha_mm.signals.world_risk import default_normal_state
from alpha_mm.strategy.quoter import QuoterConfig
from scripts.study_inventory_entries import EntryAttribution, VolatilityEntryQuoter


def test_entry_attribution_matches_fees_and_short_pnl():
    study = EntryAttribution(split_ns=100)
    study.on_fill(FillEvent("SOLUSDT", "1", "SELL", 100, 2, 0.04, 100, 0, "NORMAL", 0))
    study.on_fill(FillEvent("SOLUSDT", "2", "BUY", 99, 1, 0.0198, 99, 0, "NORMAL", 200))
    assert study.total_closed_pnl == pytest.approx(1 - 0.02 - 0.0198)
    assert study.summary()["entry_side:SELL"]["matched_slices"] == 1
    assert study.lots["SOLUSDT"][0]["qty"] == pytest.approx(1)


def test_high_volatility_policy_only_reduces_existing_inventory():
    quoter = VolatilityEntryQuoter(QuoterConfig(), 2)
    book = BookSnapshot("SOLUSDT", 0, 0, 1, [(99.9, 1)], [(100.1, 1)], 100, 0.2, 100, 0, 0)
    signal = SignalState("SOLUSDT", 0, 100, 0, 0.03, 500, False, 0, 0, 0)
    macro = default_normal_state()
    flat = quoter.compute_quotes(book, signal, macro, 0)
    long = quoter.compute_quotes(book, signal, macro, 1)
    short = quoter.compute_quotes(book, signal, macro, -1)
    assert flat.bid_px is None and flat.ask_px is None
    assert long.bid_px is None and 0 < long.ask_qty <= 1
    assert short.ask_px is None and 0 < short.bid_qty <= 1
