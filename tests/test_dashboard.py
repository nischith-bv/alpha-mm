from __future__ import annotations

import time

from fastapi.testclient import TestClient

from alpha_mm.core.events import (
    BookSnapshot,
    FillEvent,
    MacroRiskState,
    SignalState,
    TargetQuotes,
)
from alpha_mm.web.dashboard import TelemetryStore, create_dashboard_app


def _seeded_store() -> TelemetryStore:
    store = TelemetryStore(symbols=["SOLUSDT", "SUIUSDT"])
    store.update_feed_status("SOLUSDT", "SYNCED")
    store.update_feed_status("SUIUSDT", "RESYNCING")

    now_ns = time.time_ns()

    store.update_book(
        BookSnapshot(
            symbol="SOLUSDT",
            ts_exchange_ms=now_ns // 1_000_000,
            ts_local_ns=now_ns,
            last_update_id=1001,
            bids=[(185.00, 40.0), (184.99, 80.0)],
            asks=[(185.01, 35.0), (185.02, 90.0)],
            mid=185.005,
            spread=0.01,
            micro_price=185.0053,
            obi_l1=0.066,
            obi_l5=-0.03,
        )
    )
    store.update_signal(
        SignalState(
            symbol="SOLUSDT",
            ts_local_ns=now_ns,
            mid=185.005,
            alpha_hat=0.002,
            sigma=0.0005,
            kappa=1.5,
            toxic=False,
            obi_l5=-0.03,
            ofi=4.2,
            trade_imbalance=0.15,
        )
    )
    store.update_quotes(
        TargetQuotes(
            symbol="SOLUSDT",
            ts_local_ns=now_ns,
            bid_px=184.99,
            ask_px=185.02,
            bid_qty=2.0,
            ask_qty=2.0,
            reservation_px=185.006,
            reason="ACTIVE",
        )
    )
    store.update_macro_risk(
        MacroRiskState(
            risk_mode="DEFENSIVE",
            spread_mult=2.5,
            size_mult=0.25,
            macro_prior_bps=0.0,
            next_event_name="Consumer Price Index",
            next_event_utc="2026-12-17T13:30:00+00:00",
            reason="Pre-CPI blackout window",
            updated_ts=time.time(),
        )
    )
    store.record_fill(
        FillEvent(
            symbol="SOLUSDT",
            order_id="ord-1",
            side="BUY",
            price=184.99,
            qty=2.0,
            fee=0.073996,
            mid_at_fill=185.005,
            queue_ahead_start=12.5,
            risk_mode="DEFENSIVE",
            ts_fill_ns=now_ns,
        )
    )
    store.update_pnl(
        "SOLUSDT",
        position=2.0,
        spread_pnl=0.03,
        inventory_pnl=0.01,
        fees=0.073996,
    )
    store.update_markouts(
        "SOLUSDT",
        {
            "1s": {"mean_bps": 0.81, "mean_usd": 0.03, "count": 1},
            "5s": {"mean_bps": 0.40, "mean_usd": 0.015, "count": 1},
            "30s": {"mean_bps": -0.10, "mean_usd": -0.004, "count": 1},
        },
    )
    return store


def test_http_endpoints_and_pnl_math() -> None:
    store = _seeded_store()
    client = TestClient(create_dashboard_app(store, broadcast_interval_s=0.05))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["risk_mode"] == "DEFENSIVE"
    assert "SOLUSDT" in health.json()["symbols"]

    html = client.get("/")
    assert html.status_code == 200
    assert "FRED Macro Gate" in html.text

    state = client.get("/api/state").json()
    sol = state["symbols"]["SOLUSDT"]
    assert sol["quotes"]["reservation_px"] == 185.006
    assert round(sol["total_pnl"], 6) == round(0.03 + 0.01 - 0.073996, 6)
    assert sol["markouts"]["5s"]["mean_bps"] == 0.40
    assert len(state["recent_fills"]) == 1


def test_websocket_stream_payload() -> None:
    store = _seeded_store()
    client = TestClient(create_dashboard_app(store, broadcast_interval_s=0.02))

    with client.websocket_connect("/ws") as ws:
        msg = ws.receive_json()
        assert msg["macro_risk"]["risk_mode"] == "DEFENSIVE"
        assert msg["macro_risk"]["next_event_name"] == "Consumer Price Index"
        assert msg["symbols"]["SOLUSDT"]["book"]["mid"] == 185.005
