from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from alpha_mm.analytics.markouts import MarkoutTracker, NS_PER_SEC
from alpha_mm.core.events import FillEvent


def _make_fill(
    ts_s: float,
    side: str,
    price: float,
    qty: float,
    mid_at_fill: float,
    fee: float = 0.02,
    symbol: str = "SOLUSDT",
) -> FillEvent:
    return FillEvent(
        symbol=symbol,
        order_id=f"ord-{int(ts_s * 1000)}",
        side=side,  # type: ignore[arg-type]
        price=price,
        qty=qty,
        fee=fee,
        mid_at_fill=mid_at_fill,
        queue_ahead_start=10.0,
        risk_mode="NORMAL",
        ts_fill_ns=int(ts_s * NS_PER_SEC),
    )


def test_pnl_decomposition_identity_buy_and_sell_roundtrip() -> None:
    with MarkoutTracker(db_path=":memory:") as tracker:
        # 1. Buy 2 @ 99.95 when mid = 100.00 (spread_pnl = +0.10, fee = 0.04)
        tracker.on_fill(_make_fill(0.0, "BUY", price=99.95, qty=2.0, mid_at_fill=100.00, fee=0.04))
        st = tracker.get_pnl_state("SOLUSDT")
        assert st.spread_pnl == pytest.approx(0.10)
        assert st.inventory_pnl == pytest.approx(0.0)
        assert st.fees == pytest.approx(0.04)
        assert st.net_pnl == pytest.approx(st.mtm_pnl)

        # 2. Mid drops to 99.50 -> inventory loses 2 * (-0.50) = -1.00
        tracker.on_mid("SOLUSDT", mid=99.50, ts_local_ns=2 * NS_PER_SEC)
        assert st.inventory_pnl == pytest.approx(-1.00)
        assert st.net_pnl == pytest.approx(st.mtm_pnl)

        # 3. Sell 2 @ 99.55 when mid = 99.50 (spread_pnl += +0.10, fee += 0.04)
        tracker.on_fill(_make_fill(3.0, "SELL", price=99.55, qty=2.0, mid_at_fill=99.50, fee=0.04))
        assert st.position == pytest.approx(0.0)
        assert st.spread_pnl == pytest.approx(0.20)
        assert st.inventory_pnl == pytest.approx(-1.00)
        assert st.fees == pytest.approx(0.08)
        # Cash check: -199.90 - 0.04 + 199.10 - 0.04 = -0.88
        assert st.net_pnl == pytest.approx(-0.88)
        assert st.mtm_pnl == pytest.approx(-0.88)


def test_markout_horizons_and_sqlite_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "ledger.sqlite"
    with MarkoutTracker(db_path=db_file, commit_every=1) as tracker:
        # Buy at 100.00 at t=0s
        tracker.on_fill(_make_fill(0.0, "BUY", price=100.00, qty=1.0, mid_at_fill=100.05, fee=0.02))
        # Sell at 100.10 at t=0s
        tracker.on_fill(_make_fill(0.0, "SELL", price=100.10, qty=1.0, mid_at_fill=100.05, fee=0.02))

        # +1s: mid = 100.20 -> BUY markout = +0.20, SELL markout = -0.10
        resolved_1s = tracker.on_mid("SOLUSDT", mid=100.20, ts_local_ns=1 * NS_PER_SEC)
        assert resolved_1s == 2

        # +5s: mid = 99.90 -> BUY markout = -0.10, SELL markout = +0.20
        resolved_5s = tracker.on_mid("SOLUSDT", mid=99.90, ts_local_ns=5 * NS_PER_SEC)
        assert resolved_5s == 2

        # +30s not yet reached -> still 2 pending markouts
        summary = tracker.summary("SOLUSDT")
        assert summary["pending_markouts"] == 2
        assert summary["markouts"]["1s"]["count"] == 2  # type: ignore[index]
        assert summary["markouts"]["1s"]["mean_px"] == pytest.approx(0.05)  # type: ignore[index]
        assert summary["markouts"]["5s"]["mean_px"] == pytest.approx(0.05)  # type: ignore[index]
        assert summary["markouts"]["30s"]["count"] == 0  # type: ignore[index]

        tracker.record_snapshot("SOLUSDT", ts_ns=5 * NS_PER_SEC, risk_mode="NORMAL")

    # Verify persisted SQLite rows directly
    conn = sqlite3.connect(db_file)
    rows = conn.execute(
        "SELECT side, markout_1s, markout_5s, markout_30s FROM fills ORDER BY id"
    ).fetchall()
    snaps = conn.execute("SELECT COUNT(*) FROM pnl_snapshots").fetchone()[0]
    conn.close()

    assert rows[0] == ("BUY", pytest.approx(0.20), pytest.approx(-0.10), None)
    assert rows[1] == ("SELL", pytest.approx(-0.10), pytest.approx(0.20), None)
    assert snaps == 1