from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from alpha_mm.core.events import (
    BookSnapshot,
    FillEvent,
    MacroRiskState,
    SignalState,
    TargetQuotes,
)


def _iso_or_none(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    if isinstance(val, (int, float)):
        # Handle epoch seconds or milliseconds
        sec = val / 1000.0 if val > 1e12 else float(val)
        return datetime.fromtimestamp(sec, tz=timezone.utc).isoformat()
    return str(val)


@dataclass
class SymbolMetrics:
    """Mutable per-symbol telemetry snapshot pushed to the dashboard."""

    
    symbol: str
    feed_status: str = "STARTING"
    book: dict[str, Any] | None = None
    signal: dict[str, Any] | None = None
    quotes: dict[str, Any] | None = None
    position: float = 0.0
    notional_usd: float = 0.0
    spread_pnl: float = 0.0
    inventory_pnl: float = 0.0
    fees: float = 0.0
    total_pnl: float = 0.0
    fill_count: int = 0
    volume_usd: float = 0.0
    markouts: dict[str, dict[str, float | int]] = field(
        default_factory=lambda: {
            "1s": {"mean_bps": 0.0, "mean_usd": 0.0, "count": 0},
            "5s": {"mean_bps": 0.0, "mean_usd": 0.0, "count": 0},
            "30s": {"mean_bps": 0.0, "mean_usd": 0.0, "count": 0},
        }
    )


class TelemetryStore:
    """In-memory snapshot hub fed by run_live_paper.py and read by FastAPI/WS."""

    def __init__(self, symbols: list[str] | None = None, max_fills: int = 100) -> None:
        self._start_ts = time.time()
        self._symbols: dict[str, SymbolMetrics] = {
            s.upper(): SymbolMetrics(symbol=s.upper()) for s in (symbols or [])
        }
        self._fills: deque[dict[str, Any]] = deque(maxlen=max_fills)
        self._portfolio_risk: dict[str, Any] = {
            "kill_switch_tripped": False, "peak_pnl": 0.0,
            "drawdown": 0.0, "max_drawdown": 0.0,
        }
        self._macro_risk: dict[str, Any] = {
            "risk_mode": "NORMAL",
            "spread_mult": 1.0,
            "size_mult": 1.0,
            "macro_prior_bps": 0.0,
            "next_event_name": None,
            "next_event_utc": None,
            "reason": "Initialized (default NORMAL)",
            "updated_ts": time.time(),
        }

    def _ensure_symbol(self, symbol: str) -> SymbolMetrics:
        key = symbol.upper()
        if key not in self._symbols:
            self._symbols[key] = SymbolMetrics(symbol=key)
        return self._symbols[key]

    def update_feed_status(self, symbol: str, status: str) -> None:
        """Update the combined market-feed health for a symbol."""
        self._ensure_symbol(symbol).feed_status = status.upper()

    def update_book(self, snap: BookSnapshot, depth_levels: int = 10) -> None:
        m = self._ensure_symbol(snap.symbol)
        spread_bps = (snap.spread / snap.mid * 1e4) if snap.mid > 0 else 0.0
        m.book = {
            "symbol": snap.symbol,
            "ts_exchange_ms": snap.ts_exchange_ms,
            "ts_local_ns": snap.ts_local_ns,
            "last_update_id": snap.last_update_id,
            "bids": [[float(p), float(q)] for p, q in snap.bids[:depth_levels]],
            "asks": [[float(p), float(q)] for p, q in snap.asks[:depth_levels]],
            "mid": float(snap.mid),
            "spread": float(snap.spread),
            "spread_bps": spread_bps,
            "micro_price": float(snap.micro_price),
            "obi_l1": float(snap.obi_l1),
            "obi_l5": float(snap.obi_l5),
        }
        m.notional_usd = abs(m.position) * float(snap.mid)

    def update_signal(self, sig: SignalState) -> None:
        m = self._ensure_symbol(sig.symbol)
        m.signal = {
            "symbol": sig.symbol,
            "ts_local_ns": sig.ts_local_ns,
            "mid": float(sig.mid),
            "alpha_hat": float(sig.alpha_hat),
            "sigma": float(sig.sigma),
            "kappa": float(sig.kappa),
            "toxic": bool(sig.toxic),
            "obi_l5": float(sig.obi_l5),
            "ofi": float(sig.ofi),
            "trade_imbalance": float(sig.trade_imbalance),
        }

    def update_quotes(self, quotes: TargetQuotes) -> None:
        m = self._ensure_symbol(quotes.symbol)
        m.quotes = {
            "symbol": quotes.symbol,
            "ts_local_ns": quotes.ts_local_ns,
            "bid_px": None if quotes.bid_px is None else float(quotes.bid_px),
            "ask_px": None if quotes.ask_px is None else float(quotes.ask_px),
            "bid_qty": float(quotes.bid_qty),
            "ask_qty": float(quotes.ask_qty),
            "reservation_px": float(quotes.reservation_px),
            "reason": quotes.reason,
        }

    def update_macro_risk(self, state: MacroRiskState) -> None:
        self._macro_risk = {
            "risk_mode": state.risk_mode,
            "spread_mult": float(state.spread_mult),
            "size_mult": float(state.size_mult),
            "macro_prior_bps": float(state.macro_prior_bps),
            "next_event_name": state.next_event_name,
            "next_event_utc": _iso_or_none(state.next_event_utc),
            "reason": state.reason,
            "updated_ts": state.updated_ts,
        }

    def update_portfolio_risk(
        self, *, tripped: bool, peak_pnl: float, drawdown: float, max_drawdown: float
    ) -> None:
        self._portfolio_risk = {
            "kill_switch_tripped": tripped, "peak_pnl": peak_pnl,
            "drawdown": drawdown, "max_drawdown": max_drawdown,
        }

    def update_pnl(
        self,
        symbol: str,
        *,
        position: float,
        spread_pnl: float,
        inventory_pnl: float,
        fees: float,
        fill_count: int | None = None,
        volume_usd: float | None = None,
    ) -> None:
        m = self._ensure_symbol(symbol)
        m.position = float(position)
        m.spread_pnl = float(spread_pnl)
        m.inventory_pnl = float(inventory_pnl)
        m.fees = float(fees)
        m.total_pnl = m.spread_pnl + m.inventory_pnl - m.fees
        if fill_count is not None:
            m.fill_count = int(fill_count)
        if volume_usd is not None:
            m.volume_usd = float(volume_usd)
        if m.book and m.book["mid"] > 0:
            m.notional_usd = abs(m.position) * m.book["mid"]

    def update_markouts(
        self,
        symbol: str,
        markouts: dict[str, dict[str, float | int]],
    ) -> None:
        """Accepts keys like '1s', '5s', '30s' with mean_bps, mean_usd, count."""
        m = self._ensure_symbol(symbol)
        for horizon in ("1s", "5s", "30s"):
            if horizon in markouts:
                row = markouts[horizon]
                m.markouts[horizon] = {
                    "mean_bps": float(row.get("mean_bps", 0.0)),
                    "mean_usd": float(row.get("mean_usd", 0.0)),
                    "count": int(row.get("count", 0)),
                }

    def record_fill(self, fill: FillEvent) -> None:
        m = self._ensure_symbol(fill.symbol)
        m.fill_count += 1
        m.volume_usd += float(fill.price) * float(fill.qty)
        self._fills.appendleft(
            {
                "symbol": fill.symbol,
                "order_id": fill.order_id,
                "side": fill.side,
                "price": float(fill.price),
                "qty": float(fill.qty),
                "fee": float(fill.fee),
                "mid_at_fill": float(fill.mid_at_fill),
                "queue_ahead_start": float(fill.queue_ahead_start),
                "risk_mode": fill.risk_mode,
                "ts_fill_ns": fill.ts_fill_ns,
            }
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "server_ts": time.time(),
            "uptime_s": round(time.time() - self._start_ts, 1),
            "macro_risk": self._macro_risk,
            "portfolio_risk": self._portfolio_risk,
            "symbols": {k: asdict(v) for k, v in self._symbols.items()},
            "recent_fills": list(self._fills)[:50],
        }


def create_dashboard_app(
    store: TelemetryStore,
    broadcast_interval_s: float = 0.25,
) -> FastAPI:
    app = FastAPI(title="alpha-mm Live Telemetry", version="0.4.0")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)
    @app.get("/health", response_class=JSONResponse)
    async def health() -> JSONResponse:
        payload = store.to_payload()
        return JSONResponse(
            {
                "status": "ok",
                "uptime_s": payload["uptime_s"],
                "risk_mode": payload["macro_risk"]["risk_mode"],
                "symbols": list(payload["symbols"].keys()),
                "feed_status": {
                    symbol: metrics["feed_status"]
                    for symbol, metrics in payload["symbols"].items()
                },
            }
        )
    @app.get("/api/state", response_class=JSONResponse)
    async def api_state() -> JSONResponse:
        return JSONResponse(store.to_payload())

    @app.websocket("/ws")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                await ws.send_json(store.to_payload())
                await asyncio.sleep(broadcast_interval_s)
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        except Exception:
            try:
                await ws.close()
            except Exception:
                pass

    return app


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>alpha-mm // Live Paper Telemetry</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --border: #222d40;
    --text: #e2e8f0;
    --muted: #8b9bb4;
    --bid: #22c55e;
    --ask: #ef4444;
    --amber: #f59e0b;
    --cyan: #38bdf8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 13px;
    padding: 14px;
  }
  .banner {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding: 10px 14px; border-radius: 8px; margin-bottom: 12px;
    border: 1px solid var(--border); background: var(--panel);
  }
  .banner.NORMAL { border-left: 5px solid var(--bid); }
  .banner.CAUTION { border-left: 5px solid var(--amber); background: #221c10; }
  .banner.DEFENSIVE { border-left: 5px solid var(--ask); background: #261216; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 12px;
  }
  .badge.NORMAL { background: #14532d; color: #86efac; }
  .badge.CAUTION { background: #78350f; color: #fde68a; }
  .badge.DEFENSIVE { background: #7f1d1d; color: #fecaca; }
  .badge.TOXIC { background: #7f1d1d; color: #fca5a5; }
  .badge.CLEAN { background: #1e293b; color: #94a3b8; }
  .tabs { display: flex; gap: 8px; margin-bottom: 12px; align-items: center; }
  .tab {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 6px 14px; border-radius: 6px; cursor: pointer; font-family: inherit; font-weight: 700;
  }
  .tab.active { color: var(--text); border-color: var(--cyan); background: #17253b; }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 6px; }
  .grid {
    display: grid; grid-template-columns: 360px 1fr 380px; gap: 12px; margin-bottom: 12px;
  }
  @media (max-width: 1180px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px;
  }
  .card h3 {
    font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); margin-bottom: 10px; display: flex; justify-content: space-between;
  }
  .ladder-row {
    display: grid; grid-template-columns: 1fr 1fr 80px; padding: 2px 6px; position: relative;
    border-radius: 3px; align-items: center;
  }
  .ladder-row.ask { color: #fca5a5; }
  .ladder-row.bid { color: #86efac; }
  .ladder-row.my-bid { background: rgba(34, 197, 94, 0.22); outline: 1px solid var(--bid); font-weight: 700; }
  .ladder-row.my-ask { background: rgba(239, 68, 68, 0.22); outline: 1px solid var(--ask); font-weight: 700; }
  .mid-strip {
    margin: 6px 0; padding: 6px 8px; background: #0f172a; border-top: 1px solid var(--border);
    border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; font-size: 12px;
  }
  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .kv { background: #0f1622; border: 1px solid #1d2738; border-radius: 6px; padding: 8px; }
  .kv .k { color: var(--muted); font-size: 11px; margin-bottom: 3px; }
  .kv .v { font-size: 15px; font-weight: 700; }
  .pos { color: var(--bid); }
  .neg { color: var(--ask); }
  .warn { color: var(--amber); }
  .muted { color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #1c2536; }
  th { color: var(--muted); font-weight: 600; }
  .svg-wrap { width: 100%; height: 175px; background: #0f1622; border-radius: 6px; padding: 8px; }
</style>
</head>
<body>
  <div class="card" id="portfolioRisk" style="margin-bottom:12px;">Portfolio drawdown: --</div>
  <div id="macroBanner" class="banner NORMAL">
    <div>
      <span id="riskBadge" class="badge NORMAL">NORMAL</span>
      <strong style="margin-left:8px;">FRED Macro Gate</strong>
      <span id="macroReason" class="muted" style="margin-left:8px;">Waiting for telemetry...</span>
    </div>
    <div>
      <span>Spread x<strong id="spreadMult">1.00</strong></span> |
      <span>Size x<strong id="sizeMult">1.00</strong></span> |
      <span>Prior <strong id="macroPrior">0.00</strong> bps</span> |
      <span>Next: <strong id="nextEvent">None</strong> (<span id="nextCountdown" class="warn">--</span>)</span>
    </div>
  </div>

  <div class="tabs">
    <div id="symbolTabs" style="display:flex; gap:8px;"></div>
    <div style="margin-left:auto;" class="muted">
      <span id="wsDot" class="status-dot" style="background:#ef4444;"></span>
      <span id="wsStatus">Connecting...</span> | Uptime: <span id="uptime">0s</span>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h3><span>L2 Orderbook + Active Quotes</span><span id="bookSpread" class="muted">--</span></h3>
      <div id="asksBox"></div>
      <div class="mid-strip">
        <span>Mid: <strong id="midPx">--</strong></span>
        <span class="warn">r_t: <strong id="resPx">--</strong></span>
        <span style="color:var(--cyan);">uPx: <strong id="microPx">--</strong></span>
      </div>
      <div id="bidsBox"></div>
    </div>

    <div class="card">
      <h3><span>P&amp;L Decomposition &amp; Strategy State</span><span id="toxicBadge" class="badge CLEAN">CLEAN</span></h3>
      <div class="kv-grid" style="margin-bottom:10px;">
        <div class="kv"><div class="k">Total P&amp;L (USD)</div><div id="totalPnl" class="v">$0.0000</div></div>
        <div class="kv"><div class="k">Spread P&amp;L</div><div id="spreadPnl" class="v">$0.0000</div></div>
        <div class="kv"><div class="k">Inventory P&amp;L</div><div id="invPnl" class="v">$0.0000</div></div>
        <div class="kv"><div class="k">Fees Paid</div><div id="feesPnl" class="v neg">$0.0000</div></div>
        <div class="kv"><div class="k">Inventory (q_t)</div><div id="posQty" class="v">0.0000</div></div>
        <div class="kv"><div class="k">Notional Exposure</div><div id="notionalUsd" class="v">$0.00</div></div>
        <div class="kv"><div class="k">Active Bid / Ask</div><div id="activeQuotes" class="v" style="font-size:13px;">-- / --</div></div>
        <div class="kv"><div class="k">Alpha Hat / Sigma</div><div id="alphaSigma" class="v" style="font-size:13px;">-- / --</div></div>
        <div class="kv"><div class="k">OBI L1 / L5</div><div id="obiVals" class="v" style="font-size:13px;">-- / --</div></div>
        <div class="kv"><div class="k">OFI / Trade Imb</div><div id="flowVals" class="v" style="font-size:13px;">-- / --</div></div>
      </div>
      <div class="muted" style="font-size:12px;">Quote status: <span id="quoteReason">--</span></div>
    </div>

    <div class="card">
      <h3><span>Post-Fill Markout Curve (bps)</span><span id="fillCount" class="muted">0 fills</span></h3>
      <div class="svg-wrap">
        <svg id="markoutSvg" viewBox="0 0 340 155" width="100%" height="100%"></svg>
      </div>
      <div class="kv-grid" style="grid-template-columns: repeat(3, 1fr); margin-top:10px;">
        <div class="kv"><div class="k">+1s Markout</div><div id="mk1s" class="v">0.00 bps</div><div id="mk1sN" class="k">n=0</div></div>
        <div class="kv"><div class="k">+5s Markout</div><div id="mk5s" class="v">0.00 bps</div><div id="mk5sN" class="k">n=0</div></div>
        <div class="kv"><div class="k">+30s Markout</div><div id="mk30s" class="v">0.00 bps</div><div id="mk30sN" class="k">n=0</div></div>
      </div>
    </div>
  </div>

  <div class="card">
    <h3><span>Recent Paper Fills</span><span class="muted">FIFO Queue-Depleted</span></h3>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Time (UTC)</th><th>Symbol</th><th>Side</th><th>Price</th><th>Qty</th>
            <th>Mid @ Fill</th><th>Fee</th><th>Q Ahead</th><th>Risk Mode</th>
          </tr>
        </thead>
        <tbody id="fillsBody">
          <tr><td colspan="9" class="muted">No fills yet.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

<script>
  let activeSymbol = null;
  let lastPayload = null;

  function fmtNum(v, d = 4) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    return Number(v).toFixed(d);
  }
  function fmtUsd(v, d = 4) {
    if (v === null || v === undefined) return "$0.0000";
    const n = Number(v);
    return (n < 0 ? "-$" : "$") + Math.abs(n).toFixed(d);
  }
  function setSignedClass(el, v) {
    el.classList.remove("pos", "neg");
    if (v > 0) el.classList.add("pos");
    else if (v < 0) el.classList.add("neg");
  }
  function fmtCountdown(iso) {
    if (!iso) return "--";
    const diff = Math.floor((Date.parse(iso) - Date.now()) / 1000);
    if (Number.isNaN(diff)) return iso;
    const sign = diff < 0 ? "-" : "";
    const abs = Math.abs(diff);
    const h = Math.floor(abs / 3600);
    const m = Math.floor((abs % 3600) / 60);
    const s = abs % 60;
    return `${sign}${h}h ${m}m ${s}s`;
  }

  function renderTabs(symbols) {
    const keys = Object.keys(symbols);
    if (!keys.length) return;
    if (!activeSymbol || !symbols[activeSymbol]) activeSymbol = keys[0];
    const container = document.getElementById("symbolTabs");
    container.innerHTML = "";
    keys.forEach((sym) => {
      const btn = document.createElement("button");
      btn.className = "tab" + (sym === activeSymbol ? " active" : "");
      btn.textContent = sym;
      btn.onclick = () => { activeSymbol = sym; if (lastPayload) render(lastPayload); };
      container.appendChild(btn);
    });
  }

  function renderMarkoutChart(markouts) {
    const svg = document.getElementById("markoutSvg");
    const vals = [
      markouts["1s"]?.mean_bps || 0,
      markouts["5s"]?.mean_bps || 0,
      markouts["30s"]?.mean_bps || 0,
    ];
    const labels = ["+1s", "+5s", "+30s"];
    const maxAbs = Math.max(2.0, ...vals.map((v) => Math.abs(v))) * 1.25;
    const xs = [55, 170, 285];
    const yOf = (v) => 75 - (v / maxAbs) * 55;
    const pts = vals.map((v, i) => `${xs[i]},${yOf(v).toFixed(1)}`).join(" ");
    const stroke = vals[2] >= 0 ? "#22c55e" : "#ef4444";

    svg.innerHTML = `
      <line x1="20" y1="75" x2="320" y2="75" stroke="#334155" stroke-dasharray="4 3" />
      <text x="6" y="79" fill="#64748b" font-size="10">0</text>
      <text x="4" y="24" fill="#64748b" font-size="10">+${maxAbs.toFixed(1)}</text>
      <text x="4" y="134" fill="#64748b" font-size="10">-${maxAbs.toFixed(1)}</text>
      <polyline fill="none" stroke="${stroke}" stroke-width="2.5" points="${pts}" />
      ${vals.map((v, i) => `
        <circle cx="${xs[i]}" cy="${yOf(v).toFixed(1)}" r="4.5" fill="${v >= 0 ? '#22c55e' : '#ef4444'}" />
        <text x="${xs[i]}" y="149" text-anchor="middle" fill="#94a3b8" font-size="11">${labels[i]}</text>
      `).join("")}
    `;
  }

  function render(data) {
    lastPayload = data;
    const risk = data.portfolio_risk || {};
    const riskEl = document.getElementById("portfolioRisk");
    riskEl.textContent = `Portfolio drawdown: ${fmtUsd(risk.drawdown)} / ${fmtUsd(risk.max_drawdown)} | Peak: ${fmtUsd(risk.peak_pnl)} | ${risk.kill_switch_tripped ? "TRIPPED" : "Monitoring"}`;
    riskEl.className = "card" + (risk.kill_switch_tripped ? " neg" : "");
    document.getElementById("uptime").textContent = `${data.uptime_s}s`;

    // Macro banner
    const mr = data.macro_risk || {};
    const mode = mr.risk_mode || "NORMAL";
    document.getElementById("macroBanner").className = `banner ${mode}`;
    const rb = document.getElementById("riskBadge");
    rb.className = `badge ${mode}`;
    rb.textContent = mode;
    document.getElementById("macroReason").textContent = mr.reason || "";
    document.getElementById("spreadMult").textContent = fmtNum(mr.spread_mult, 2);
    document.getElementById("sizeMult").textContent = fmtNum(mr.size_mult, 2);
    document.getElementById("macroPrior").textContent = fmtNum(mr.macro_prior_bps, 2);
    document.getElementById("nextEvent").textContent = mr.next_event_name || "None scheduled";
    document.getElementById("nextCountdown").textContent = fmtCountdown(mr.next_event_utc);

    renderTabs(data.symbols || {});
    const sym = (data.symbols || {})[activeSymbol];
    if (!sym) return;

    const book = sym.book;
    const sig = sym.signal;
    const q = sym.quotes;

    // L2 Book
    if (book) {
      document.getElementById("bookSpread").textContent = `${fmtNum(book.spread_bps, 2)} bps`;
      document.getElementById("midPx").textContent = fmtNum(book.mid, 4);
      document.getElementById("microPx").textContent = fmtNum(book.micro_price, 4);
      document.getElementById("obiVals").textContent = `${fmtNum(book.obi_l1, 2)} / ${fmtNum(book.obi_l5, 2)}`;

      const myBid = q?.bid_px;
      const myAsk = q?.ask_px;
      const asks = [...(book.asks || [])].slice(0, 8).reverse();
      const bids = (book.bids || []).slice(0, 8);

      const asksBox = document.getElementById("asksBox");
      asksBox.innerHTML = "";
      asks.forEach(([px, qty]) => {
        const isMine = myAsk !== null && myAsk !== undefined && Math.abs(px - myAsk) < 1e-9;
        const row = document.createElement("div");
        row.className = "ladder-row ask" + (isMine ? " my-ask" : "");
        row.innerHTML = `<span>${fmtNum(px, 4)}</span><span>${fmtNum(qty, 2)}</span><span style="text-align:right;">${isMine ? "MY ASK" : ""}</span>`;
        asksBox.appendChild(row);
      });

      const bidsBox = document.getElementById("bidsBox");
      bidsBox.innerHTML = "";
      bids.forEach(([px, qty]) => {
        const isMine = myBid !== null && myBid !== undefined && Math.abs(px - myBid) < 1e-9;
        const row = document.createElement("div");
        row.className = "ladder-row bid" + (isMine ? " my-bid" : "");
        row.innerHTML = `<span>${fmtNum(px, 4)}</span><span>${fmtNum(qty, 2)}</span><span style="text-align:right;">${isMine ? "MY BID" : ""}</span>`;
        bidsBox.appendChild(row);
      });
    }

    // Quotes & Signals
    document.getElementById("resPx").textContent = q ? fmtNum(q.reservation_px, 4) : "--";
    document.getElementById("activeQuotes").textContent = q
      ? `${fmtNum(q.bid_px, 4)} / ${fmtNum(q.ask_px, 4)}`
      : "-- / --";
    document.getElementById("quoteReason").textContent = q?.reason || "--";

    if (sig) {
      const tb = document.getElementById("toxicBadge");
      tb.className = "badge " + (sig.toxic ? "TOXIC" : "CLEAN");
      tb.textContent = sig.toxic ? "TOXIC FLOW" : "FLOW OK";
      document.getElementById("alphaSigma").textContent = `${fmtNum(sig.alpha_hat, 5)} / ${fmtNum(sig.sigma, 5)}`;
      document.getElementById("flowVals").textContent = `${fmtNum(sig.ofi, 2)} / ${fmtNum(sig.trade_imbalance, 2)}`;
    }

    // P&L
    const tp = document.getElementById("totalPnl");
    tp.textContent = fmtUsd(sym.total_pnl);
    setSignedClass(tp, sym.total_pnl);
    const sp = document.getElementById("spreadPnl");
    sp.textContent = fmtUsd(sym.spread_pnl);
    setSignedClass(sp, sym.spread_pnl);
    const ip = document.getElementById("invPnl");
    ip.textContent = fmtUsd(sym.inventory_pnl);
    setSignedClass(ip, sym.inventory_pnl);
    document.getElementById("feesPnl").textContent = fmtUsd(-Math.abs(sym.fees));
    document.getElementById("posQty").textContent = fmtNum(sym.position, 4);
    document.getElementById("notionalUsd").textContent = fmtUsd(sym.notional_usd, 2);
    document.getElementById("fillCount").textContent = `${sym.fill_count} fills`;

    // Markouts
    const mk = sym.markouts || {};
    [["1s", "mk1s"], ["5s", "mk5s"], ["30s", "mk30s"]].forEach(([h, id]) => {
      const val = mk[h]?.mean_bps || 0;
      const el = document.getElementById(id);
      el.textContent = `${val.toFixed(2)} bps`;
      setSignedClass(el, val);
      document.getElementById(`${id}N`).textContent = `n=${mk[h]?.count || 0}`;
    });
    renderMarkoutChart(mk);

    // Recent Fills
    const tbody = document.getElementById("fillsBody");
    const fills = data.recent_fills || [];
    if (!fills.length) {
      tbody.innerHTML = `<tr><td colspan="9" class="muted">No fills yet.</td></tr>`;
    } else {
      tbody.innerHTML = "";
      fills.slice(0, 20).forEach((f) => {
        const tr = document.createElement("tr");
        const ts = new Date(Math.floor(f.ts_fill_ns / 1e6)).toISOString().slice(11, 23);
        const sideCls = f.side === "BUY" ? "pos" : "neg";
        tr.innerHTML = `
          <td>${ts}</td>
          <td>${f.symbol}</td>
          <td class="${sideCls}"><strong>${f.side}</strong></td>
          <td>${fmtNum(f.price, 4)}</td>
          <td>${fmtNum(f.qty, 3)}</td>
          <td>${fmtNum(f.mid_at_fill, 4)}</td>
          <td>${fmtUsd(f.fee, 5)}</td>
          <td>${fmtNum(f.queue_ahead_start, 2)}</td>
          <td>${f.risk_mode}</td>
        `;
        tbody.appendChild(tr);
      });
    }
  }

  function connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => {
      document.getElementById("wsDot").style.background = "#22c55e";
      document.getElementById("wsStatus").textContent = "Live";
    };
    ws.onmessage = (ev) => {
      try { render(JSON.parse(ev.data)); } catch (e) { console.error(e); }
    };
    ws.onclose = () => {
      document.getElementById("wsDot").style.background = "#ef4444";
      document.getElementById("wsStatus").textContent = "Reconnecting...";
      setTimeout(connect, 1500);
    };
  }
  connect();
</script>
</body>
</html>
"""
