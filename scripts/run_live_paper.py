from __future__ import annotations

import argparse
import asyncio
import dataclasses
import logging
import os
import random
import signal
import time
from pathlib import Path
from typing import Any, TypeVar

import uvicorn
import yaml
from dotenv import load_dotenv

from alpha_mm.core.events import (
    BookSnapshot,
    FillEvent,
    MacroRiskState,
    SignalState,
    TargetQuotes,
    TradeEvent,
)
from alpha_mm.web.dashboard import TelemetryStore, create_dashboard_app

log = logging.getLogger("alpha_mm.live_paper")
T = TypeVar("T")


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _build_dataclass(cls: type[T], data: dict[str, Any] | None) -> T:
    """Instantiate a dataclass using only keys that match its declared fields."""
    if not data:
        return cls()
    valid = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - valid)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} configuration keys: {', '.join(unknown)}")
    return cls(**data)


def _call_or_value(obj: Any, attr: str, default: Any = 0.0) -> Any:
    val = getattr(obj, attr, default)
    return val() if callable(val) else val


class LivePaperRunner:
    """Coordinates feeds, recorder, signals, FRED sidecar, quoter, paper sim, markouts, and UI."""

    def __init__(
        self,
        cfg: dict[str, Any],
        macro_cfg_path: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 8000,
        enable_recorder: bool = True,
        mock_mode: bool = False,
    ) -> None:
        self.cfg = cfg
        self.macro_cfg_path = macro_cfg_path
        self.host = host
        self.port = port
        self.enable_recorder = enable_recorder
        self.mock_mode = mock_mode

        raw_symbols = cfg.get("symbols", ["SOLUSDT", "SUIUSDT"])
        self.symbols: list[str] = [
            (s["symbol"] if isinstance(s, dict) else str(s)).upper()
            for s in raw_symbols
        ]
        raw_rec_only = cfg.get("record_only_symbols", [])
        self.record_only_symbols: list[str] = [
            (s["symbol"] if isinstance(s, dict) else str(s)).upper()
            for s in raw_rec_only
            if (s["symbol"] if isinstance(s, dict) else str(s)).upper() not in self.symbols
        ]
        self._record_only_set: set[str] = set(self.record_only_symbols)
        self.all_symbols: list[str] = self.symbols + self.record_only_symbols

        self.store = TelemetryStore(symbols=self.symbols)
        self.stop_event = asyncio.Event()
        self._bg_tasks: list[asyncio.Task[Any]] = []
        self._last_books: dict[str, BookSnapshot] = {}
        self._last_signals: dict[str, SignalState] = {}
        self._feed_components: dict[str, dict[str, str]] = {
            sym: {"depth": "CONNECTING", "trade": "CONNECTING"}
            for sym in self.all_symbols
        }
        self._record_only_status: dict[str, str] = {s: "CONNECTING" for s in self.record_only_symbols}
        self._last_snapshot_ns: dict[str, int] = {s: 0 for s in self.symbols}
        self._snapshot_interval_ns = 10_000_000_000  # 10s SQLite equity snapshots
        self._last_macro_eval_s = 0.0
        self._cached_macro: MacroRiskState | None = None
        self._drawdown_cancels_sent = False

        # Live runtime components
        self.recorder: Any = None
        self.ws_feed: Any = None
        self.alpha_model: Any = None
        self.world_risk: Any = None
        self.quoter: Any = None
        self.exec_engine: Any = None
        self.markouts: Any = None
    async def _on_feed_status(
        self,
        symbol: str,
        component: str,
        status: str,
    ) -> None:
        sym = symbol.upper()
        component = component.lower()
        status = status.upper()


        if sym not in self._feed_components:
            return
        if component not in ("depth", "trade"):
            return

        previous_component = self._feed_components[sym][component]
        is_rec_only = sym in self._record_only_set
        previous_combined = (
            self._record_only_status[sym]
            if is_rec_only
            else self.store.to_payload()["symbols"][sym]["feed_status"]
        )

        self._feed_components[sym][component] = status

        components = self._feed_components[sym]

        if components["depth"] == "DISCONNECTED" or components["trade"] == "DISCONNECTED":
            combined = "DISCONNECTED"
        elif components["depth"] == "RESYNCING":
            combined = "RESYNCING"
        elif components["depth"] == "SYNCED" and components["trade"] == "CONNECTED":
            combined = "SYNCED"
        else:
            combined = "CONNECTING"

        if is_rec_only:
            self._record_only_status[sym] = combined
        else:
            self.store.update_feed_status(sym, combined)

        if combined != "SYNCED":
            self._last_books.pop(sym, None)

            if not is_rec_only and self.exec_engine is not None:
                self.exec_engine.emergency_cancel(sym)

        if previous_component != status or previous_combined != combined:
            tag = " [record-only]" if is_rec_only else ""
            log.info(
                "Feed health %s%s: depth=%s trade=%s combined=%s",
                sym,
                tag,
                components["depth"],
                components["trade"],
                combined,
            )
    def _current_macro_state(self) -> MacroRiskState:
        if self.world_risk is not None:
            now = time.monotonic()
            if self._cached_macro is None or (now - self._last_macro_eval_s) >= 1.0:
                self._cached_macro = self.world_risk.evaluate()
                self._last_macro_eval_s = now
            return self._cached_macro

        from alpha_mm.signals.world_risk import default_normal_state

        return default_normal_state("FRED sidecar inactive (default NORMAL)")

    def _init_live_components(self) -> None:
        from alpha_mm.analytics.markouts import MarkoutTracker
        from alpha_mm.execution.paper_sim import AsyncPaperExecutionEngine, PaperSimConfig
        from alpha_mm.feeds.binance_ws import BinanceMarketFeed
        from alpha_mm.recorder.parquet_sink import ParquetRecorder
        from alpha_mm.signals.alpha import LinearAlphaConfig, LinearMicrostructureAlpha
        from alpha_mm.signals.features import FeatureConfig
        from alpha_mm.signals.world_risk import WorldRiskMonitor
        from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter, QuoterConfig, SymbolSpec

        # 1. Parquet recorder
        if self.enable_recorder:
            rec_cfg = self.cfg.get("recorder", {})
            self.recorder = ParquetRecorder(
                output_dir=rec_cfg.get("output_dir", "data/parquet"),
                flush_interval_sec=float(rec_cfg.get("flush_interval_sec", 30.0)),
                max_buffer_rows=int(rec_cfg.get("max_buffer_rows", 5000)),
            )

        # 2. Features + Linear microstructure alpha
        feat_cfg = _build_dataclass(FeatureConfig, self.cfg.get("signals"))
        raw_alpha = dict(self.cfg.get("alpha", {}))
        alpha_fields = {f.name for f in dataclasses.fields(LinearAlphaConfig)}
        if "weights" not in alpha_fields and isinstance(raw_alpha.get("weights"), dict):
            for k, v in raw_alpha["weights"].items():
                raw_alpha.setdefault(k, v)
                raw_alpha.setdefault(f"w_{k}", v)
        alpha_cfg = _build_dataclass(LinearAlphaConfig, raw_alpha)
        self.alpha_model = LinearMicrostructureAlpha(
            alpha_config=alpha_cfg,
            feature_config=feat_cfg,
        )

        # 3. Avellaneda-Stoikov + Cartea-Jaimungal quoter
        strat_raw = dict(self.cfg.get("strategy", {}))
        if isinstance(strat_raw.get("symbols"), dict):
            parsed_specs: dict[str, SymbolSpec] = {}
            for sym, spec_dict in strat_raw["symbols"].items():
                payload = dict(spec_dict or {})
                parsed_specs[sym.upper()] = _build_dataclass(SymbolSpec, payload)
            strat_raw["symbols"] = parsed_specs
        quoter_cfg = _build_dataclass(QuoterConfig, strat_raw)
        self.quoter = AvellanedaStoikovQuoter(config=quoter_cfg)

        # 4. Latency + FIFO queue-aware paper simulator
        paper_dict = {
            **self.cfg.get("fees", {}),
            **self.cfg.get("latency_sim", {}),
        }
        paper_fields = {f.name for f in dataclasses.fields(PaperSimConfig)}
        paper_dict.update({k: v for k, v in self.cfg.items() if k in paper_fields})
        # Use the same per-symbol limit as the quoter.
        paper_dict["max_position_notional_usd"] = quoter_cfg.max_notional_usd
        edge_mode = quoter_cfg.resolved_edge_mode
        paper_dict["min_edge_bps"] = quoter_cfg.min_edge_bps if edge_mode in {"both", "entry_only"} else None
        paper_dict["edge_entry_only"] = edge_mode == "entry_only"
        paper_dict["dust_notional_usd"] = quoter_cfg.dust_notional_usd
        paper_dict["min_edge_bps_by_symbol"] = (
            {
                sym: spec.min_edge_bps
                for sym, spec in quoter_cfg.symbols.items()
                if spec.min_edge_bps is not None
            }
            if edge_mode in {"both", "entry_only"}
            else {}
        )
        paper_dict["max_position_notional_usd_by_symbol"] = {
            sym: spec.max_notional_usd
            for sym, spec in quoter_cfg.symbols.items()
            if spec.max_notional_usd is not None
        }
        paper_cfg = PaperSimConfig.from_dict(paper_dict)
        self.exec_engine = AsyncPaperExecutionEngine(config=paper_cfg)

        # 5. Markouts + SQLite P&L ledger
        db_path = Path(self.cfg.get("analytics", {}).get("sqlite_path", "data/paper_ledger.sqlite3"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.markouts = MarkoutTracker(db_path=db_path)

        # 6. FRED macro risk sidecar
        fred_key = os.getenv("FRED_API_KEY", "").strip()
        if self.macro_cfg_path.exists():
            self.world_risk = WorldRiskMonitor(
                config_path=self.macro_cfg_path,
                api_key=fred_key or None,
            )
            if not fred_key:
                log.warning("FRED_API_KEY missing; using configured static macro events only.")
        else:
            log.warning(
                "Macro config %s absent; running with NORMAL macro gate.",
                self.macro_cfg_path,
            )

        # 7. Split /public + /market Binance USD-M Futures WebSocket feed
        book_cfg = self.cfg.get("book", {})
        self.ws_feed = BinanceMarketFeed(
            symbols=self.all_symbols,
            on_book=self._on_book,
            on_trade=self._on_trade,
            on_status=self._on_feed_status,
            depth_speed=str(book_cfg.get("depth_speed", "100ms")),
            snapshot_limit=int(book_cfg.get("snapshot_limit", 1000)),
            top_n=int(book_cfg.get("top_n_levels", 20)),
        )

    def _portfolio_mtm_pnl(self) -> float:
        total = 0.0
        for sym in self.symbols:
            st = self.markouts.get_pnl_state(sym)
            total += float(_call_or_value(st, "mtm_pnl", 0.0))
        return total

    async def _check_portfolio_drawdown(self, ts_local_ns: int) -> bool:
        """Latch and send cancels for every symbol on a portfolio breach."""
        tripped = self.quoter.check_drawdown(self._portfolio_mtm_pnl())
        self.store.update_portfolio_risk(
            tripped=tripped, peak_pnl=self.quoter.peak_pnl,
            drawdown=self.quoter.drawdown, max_drawdown=self.quoter.cfg.max_drawdown_usd,
        )
        if tripped and not self._drawdown_cancels_sent:
            log.warning("Portfolio drawdown switch tripped; cancelling all paper quotes")
            for sym in self.symbols:
                await self.exec_engine.cancel_all(sym, ts_local_ns, risk_mode="DRAWDOWN")
                book = self._last_books.get(sym)
                self.store.update_quotes(TargetQuotes(
                    symbol=sym, ts_local_ns=ts_local_ns, bid_px=None, ask_px=None,
                    bid_qty=0.0, ask_qty=0.0,
                    reservation_px=book.mid if book else 0.0,
                    reason="KILL_SWITCH_DRAWDOWN",
                ))
            self._drawdown_cancels_sent = True
        return tripped

    def _handle_fills(self, fills: list[FillEvent]) -> None:
        for fill in fills:
            st_before = self.markouts.get_pnl_state(fill.symbol)
            pos_before = float(getattr(st_before, "position", 0.0))
            sgn = 1.0 if fill.side == "BUY" else -1.0
            pos_after = pos_before + sgn * fill.qty
            if abs(pos_before * fill.price) < 1e-6 or pos_before * sgn > 0:
                role = "ENTRY"
            elif pos_before * pos_after >= -1e-6:
                role = "REDUCE"
            else:
                role = "FLIP"

            sig = self._last_signals.get(fill.symbol.upper())
            mid_ref = fill.mid_at_fill if fill.mid_at_fill > 0 else fill.price
            sigma_bps = (sig.sigma / mid_ref * 1e4) if (sig is not None and mid_ref > 0) else 0.0
            alpha_bps = (sig.alpha_hat / mid_ref * 1e4) if (sig is not None and mid_ref > 0) else 0.0
            vol_gate = self.quoter.is_vol_gate_active(fill.symbol) if self.quoter is not None else False
            fast_ret = self.quoter.fast_ret_10s_bps(fill.symbol) if self.quoter is not None else 0.0
            pos_before_usd = pos_before * fill.mid_at_fill

            self.markouts.on_fill(fill)
            self.markouts.record_fill_context(
                fill_row_id=getattr(self.markouts, "_last_fill_row_id", None),
                order_id=fill.order_id,
                symbol=fill.symbol,
                ts_fill_ns=fill.ts_fill_ns,
                role=role,
                sigma_bps=sigma_bps,
                alpha_bps=alpha_bps,
                vol_gate_active=vol_gate,
                fast_ret_10s_bps=fast_ret,
                pos_before_usd=pos_before_usd,
            )
            self.store.record_fill(fill)
            log.info(
                "FILL %s %s role=%s qty=%.4f px=%.5f mid=%.5f fee=%.5f q=%.1f sig=%.2fbps alpha=%+.2fbps ret10=%.1fbps vg=%s mode=%s",
                fill.symbol,
                fill.side,
                role,
                fill.qty,
                fill.price,
                fill.mid_at_fill,
                fill.fee,
                fill.queue_ahead_start,
                sigma_bps,
                alpha_bps,
                fast_ret,
                vol_gate,
                fill.risk_mode,
            )
    async def _on_book(self, snap: BookSnapshot) -> None:
        sym = snap.symbol.upper()

        if self._feed_components.get(sym, {}).get("depth") != "SYNCED":
            return

        if self.ws_feed is None or not self.ws_feed.books[sym].synced:
            return

        if self._feed_components.get(sym, {}).get("trade") != "CONNECTED":
            return

        self._last_books[sym] = snap
        macro = self._current_macro_state()

        if sym in self._record_only_set:
            if self.recorder is not None:
                self.recorder.record_book(snap, risk_mode=macro.risk_mode)
            return

        self.store.update_macro_risk(macro)
        self.store.update_book(snap)

        if self.recorder is not None:
            self.recorder.record_book(snap, risk_mode=macro.risk_mode)

        await self.exec_engine.on_book(snap)
        self.markouts.on_book(snap)
        tripped = await self._check_portfolio_drawdown(snap.ts_local_ns)

        # Update microstructure features + alpha signal
        sig: SignalState = self.alpha_model.on_book(snap)
        self._last_signals[sym] = sig
        self.store.update_signal(sig)

        # Throttled quoting via AvellanedaStoikovQuoter.on_tick
        pos = float(self.exec_engine.get_position(sym))
        total_pnl = self._portfolio_mtm_pnl()
        quotes: TargetQuotes | None = None if tripped else self.quoter.on_tick(
            book=snap,
            signal=sig,
            macro=macro,
            position=pos,
            total_pnl=total_pnl,
        )
        if quotes is not None:
            fills = await self.exec_engine.submit_quotes(
                quotes=quotes,
                book=snap,
                risk_mode=macro.risk_mode,
            )
            if fills:
                self._handle_fills(fills)
                tripped = await self._check_portfolio_drawdown(snap.ts_local_ns)
            if not tripped:
                self.store.update_quotes(quotes)

        # Periodic SQLite state snapshot
        if snap.ts_local_ns - self._last_snapshot_ns[sym] >= self._snapshot_interval_ns:
            self.markouts.record_snapshot(sym, snap.ts_local_ns, risk_mode=macro.risk_mode)
            self._last_snapshot_ns[sym] = snap.ts_local_ns

        self._sync_analytics_to_store(sym)

    async def _on_trade(self, trade: TradeEvent) -> None:
        sym = trade.symbol.upper()
        is_rec_only = sym in self._record_only_set
        status = (
            self._record_only_status.get(sym)
            if is_rec_only
            else self.store.to_payload()["symbols"][sym]["feed_status"]
        )
        if status != "SYNCED":
            return

        book = self._last_books.get(sym)
        if book is None:
            return
        if self.ws_feed is None or not self.ws_feed.books[sym].synced:
            return

        if self._feed_components.get(sym, {}).get("trade") != "CONNECTED":
            return
        macro = self._current_macro_state()

        if self.recorder is not None:
            self.recorder.record_trade(trade, risk_mode=macro.risk_mode)

        if is_rec_only:
            return

        self.alpha_model.on_trade(trade)

        fills = await self.exec_engine.on_trade(trade, book=book)
        if fills:
            self._handle_fills(fills)
            await self._check_portfolio_drawdown(trade.ts_local_ns)

        self._sync_analytics_to_store(sym)

    def _sync_analytics_to_store(self, symbol: str) -> None:
        if self.markouts is None:
            return
        st = self.markouts.get_pnl_state(symbol)
        pos = float(self.exec_engine.get_position(symbol)) if self.exec_engine is not None else 0.0
        spread_pnl = float(getattr(st, "spread_pnl", 0.0))
        inv_pnl = float(getattr(st, "inventory_pnl", 0.0))
        fees = float(getattr(st, "fees", getattr(st, "total_fees", getattr(st, "fees_paid", 0.0))))

        self.store.update_pnl(
            symbol,
            position=pos,
            spread_pnl=spread_pnl,
            inventory_pnl=inv_pnl,
            fees=fees,
        )

        raw_mk = self.markouts.get_markout_stats(symbol)
        formatted: dict[str, dict[str, float | int]] = {}
        for horizon_s, hstats in raw_mk.items():
            formatted[f"{horizon_s}s"] = {
                "mean_bps": float(_call_or_value(hstats, "mean_bps", 0.0)),
                "mean_usd": float(_call_or_value(hstats, "mean_px", 0.0)),
                "count": int(getattr(hstats, "count", getattr(hstats, "n", 0))),
            }
        self.store.update_markouts(symbol, formatted)

    async def _run_mock_loop(self) -> None:
        """Synthetic feed for verifying dashboard, WS broadcast, and shutdown cleanly."""
        prices = {"SOLUSDT": 185.40, "SUIUSDT": 3.82}
        positions = {s: 0.0 for s in self.symbols}
        spread_pnl = {s: 0.0 for s in self.symbols}
        fees = {s: 0.0 for s in self.symbols}
        step = 0

        self.store.update_macro_risk(
            MacroRiskState(
                risk_mode="NORMAL",
                spread_mult=1.0,
                size_mult=1.0,
                macro_prior_bps=0.0,
                next_event_name="Consumer Price Index (MOCK)",
                next_event_utc=time.time() + 5400,
                reason="Mock telemetry stream active",
                updated_ts=time.time(),
            )
        )

        while not self.stop_event.is_set():
            step += 1
            now_ns = time.time_ns()
            for sym in self.symbols:
                base = prices.get(sym, 100.0)
                tick = 0.01 if base > 20 else 0.0001
                base = max(tick * 10, base + random.gauss(0, tick * 1.5))
                prices[sym] = base
                best_bid = round(base - tick / 2, 4)
                best_ask = round(best_bid + tick, 4)
                bids = [(round(best_bid - i * tick, 4), round(random.uniform(15, 180), 2)) for i in range(10)]
                asks = [(round(best_ask + i * tick, 4), round(random.uniform(15, 180), 2)) for i in range(10)]
                mid = (best_bid + best_ask) / 2.0
                obi1 = (bids[0][1] - asks[0][1]) / (bids[0][1] + asks[0][1])
                micro = best_bid + tick * (bids[0][1] / (bids[0][1] + asks[0][1]))

                snap = BookSnapshot(
                    symbol=sym,
                    ts_exchange_ms=now_ns // 1_000_000,
                    ts_local_ns=now_ns,
                    last_update_id=step,
                    bids=bids,
                    asks=asks,
                    mid=mid,
                    spread=best_ask - best_bid,
                    micro_price=micro,
                    obi_l1=obi1,
                    obi_l5=obi1 * 0.7,
                )
                self.store.update_book(snap)

                alpha = obi1 * tick * 0.8
                res_px = mid + alpha - positions[sym] * tick * 0.15
                sig = SignalState(
                    symbol=sym,
                    ts_local_ns=now_ns,
                    mid=mid,
                    alpha_hat=alpha,
                    sigma=0.00045,
                    kappa=1.8,
                    toxic=abs(obi1) > 0.88,
                    obi_l5=obi1 * 0.7,
                    ofi=random.gauss(0, 12),
                    trade_imbalance=random.uniform(-0.6, 0.6),
                )
                self.store.update_signal(sig)

                q = TargetQuotes(
                    symbol=sym,
                    ts_local_ns=now_ns,
                    bid_px=bids[1][0],
                    ask_px=asks[1][0],
                    bid_qty=2.0 if base > 20 else 50.0,
                    ask_qty=2.0 if base > 20 else 50.0,
                    reservation_px=res_px,
                    reason="MOCK_QUOTING",
                )
                self.store.update_quotes(q)

                if step % 12 == 0:
                    # is_buyer_maker=True -> aggressive SELL hits our resting BID
                    is_buyer_maker = random.choice([True, False])
                    side = "BUY" if is_buyer_maker else "SELL"
                    fill_px = q.bid_px if side == "BUY" else q.ask_px
                    qty = q.bid_qty if side == "BUY" else q.ask_qty
                    assert fill_px is not None
                    fee = fill_px * qty * 0.00020
                    positions[sym] += qty if side == "BUY" else -qty
                    spread_pnl[sym] += abs(mid - fill_px) * qty
                    fees[sym] += fee
                    self.store.record_fill(
                        FillEvent(
                            symbol=sym,
                            order_id=f"mock-{sym}-{step}",
                            side=side,
                            price=fill_px,
                            qty=qty,
                            fee=fee,
                            mid_at_fill=mid,
                            queue_ahead_start=round(random.uniform(5, 60), 2),
                            risk_mode="NORMAL",
                            ts_fill_ns=now_ns,
                        )
                    )
                    self.store.update_pnl(
                        sym,
                        position=positions[sym],
                        spread_pnl=spread_pnl[sym],
                        inventory_pnl=random.uniform(-0.08, 0.08),
                        fees=fees[sym],
                    )
                    self.store.update_markouts(
                        sym,
                        {
                            "1s": {"mean_bps": 1.45, "mean_usd": 0.04, "count": step // 12},
                            "5s": {"mean_bps": 0.92, "mean_usd": 0.02, "count": step // 12},
                            "30s": {"mean_bps": 0.35, "mean_usd": 0.01, "count": step // 12},
                        },
                    )
            await asyncio.sleep(0.25)

    async def run(self) -> None:
        app = create_dashboard_app(self.store)
        uv_cfg = uvicorn.Config(
            app=app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(uv_cfg)
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

        self._bg_tasks.append(asyncio.create_task(server.serve(), name="uvicorn"))
        log.info("Dashboard listening on http://%s:%d", self.host, self.port)

        if self.mock_mode:
            log.info("Starting in --mock mode (no live Binance/FRED connections).")
            self._bg_tasks.append(asyncio.create_task(self._run_mock_loop(), name="mock_loop"))
        else:
            self._init_live_components()
            if self.world_risk is not None:
                # start() owns its poll/clock tasks and returns after scheduling them.
                await self.world_risk.start()
            if self.recorder is not None:
                self._bg_tasks.append(asyncio.create_task(self.recorder.run(), name="parquet_recorder"))
            self._bg_tasks.append(asyncio.create_task(self.ws_feed.run(), name="binance_ws"))

        stop_waiter = asyncio.create_task(self.stop_event.wait(), name="runner-stop-wait")
        monitored = list(self._bg_tasks)
        done, _ = await asyncio.wait(
            [stop_waiter, *monitored], return_when=asyncio.FIRST_COMPLETED
        )
        if stop_waiter not in done:
            for task in done:
                if task is not stop_waiter:
                    if task.cancelled():
                        log.error("Background service %s was cancelled unexpectedly", task.get_name())
                    elif task.exception() is not None:
                        log.error(
                            "Background service %s failed; initiating shutdown: %s",
                            task.get_name(), task.exception(),
                        )
                    else:
                        log.error("Background service %s exited unexpectedly", task.get_name())
            self.stop_event.set()
        stop_waiter.cancel()
        await asyncio.gather(stop_waiter, return_exceptions=True)
        log.info("Shutdown requested; draining tasks and flushing state...")

        if self.ws_feed is not None:
            self.ws_feed.stop()
        if self.world_risk is not None:
            try:
                await self.world_risk.stop()
            except Exception as exc:
                log.exception("WorldRiskMonitor stop error: %s", exc)

        server.should_exit = True
        for task in self._bg_tasks:
            if task.get_name() != "uvicorn":
                task.cancel()
        await asyncio.gather(*self._bg_tasks, return_exceptions=True)

        await self._shutdown_components()

    async def _shutdown_components(self) -> None:
        now_ns = time.time_ns()
        risk_mode = self._cached_macro.risk_mode if self._cached_macro else "NORMAL"

        if self.exec_engine is not None:
            for sym in self.symbols:
                try:
                    self.exec_engine.emergency_cancel(sym)
                except Exception as exc:
                    log.exception("Emergency cancel failed for %s: %s", sym, exc)

        if self.recorder is not None:
            try:
                await self.recorder.close()
            except Exception as exc:
                log.exception("ParquetRecorder close error: %s", exc)

        if self.markouts is not None:
            try:
                self.markouts.flush()
                self.markouts.close()
            except Exception as exc:
                log.exception("MarkoutTracker close error: %s", exc)

        log.info("Clean shutdown complete.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="alpha-mm live paper-trading daemon + telemetry UI")
    p.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    p.add_argument("--macro-config", type=Path, default=Path("config/macro_events.yaml"))
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-recorder", action="store_true", help="Disable Parquet recording")
    p.add_argument("--mock", action="store_true", help="Run synthetic telemetry loop to test UI")
    return p.parse_args()


async def main() -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args()
    cfg = load_yaml(args.config) if args.config.exists() else {"symbols": ["SOLUSDT", "SUIUSDT"]}

    runner = LivePaperRunner(
        cfg=cfg,
        macro_cfg_path=args.macro_config,
        host=args.host,
        port=args.port,
        enable_recorder=not args.no_recorder,
        mock_mode=args.mock,
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, runner.stop_event.set)
        except NotImplementedError:
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(runner.stop_event.set))

    await runner.run()


if __name__ == "__main__":
    asyncio.run(main())
