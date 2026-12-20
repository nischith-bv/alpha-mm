"""Compare legacy and corrected paper matching on a local recording window."""

from __future__ import annotations

import argparse
import heapq
import json
import math
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

from alpha_mm.core.events import BookSnapshot, TradeEvent
from alpha_mm.execution.paper_sim import PaperExecutionEngine, PaperSimConfig
from alpha_mm.signals.alpha import LinearMicrostructureAlpha
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter
from alpha_mm.signals.world_risk import default_normal_state
from scripts.replay_backtest import _load_configs


class LegacyMatcher(PaperExecutionEngine):
    """Reproduce the original unconditional print-through rule."""

    def _match_buy_order(self, order, trade):
        if trade.price < order.price - self.config.price_eps:
            order.queue_ahead = 0.0
            return self._record_fill(order, order.remaining_qty, trade)
        return super()._match_buy_order(order, trade)

    def _match_sell_order(self, order, trade):
        if trade.price > order.price + self.config.price_eps:
            order.queue_ahead = 0.0
            return self._record_fill(order, order.remaining_qty, trade)
        return super()._match_sell_order(order, trade)


class ForecastDiagnostics:
    """Score one prediction per second against subsequent recorded mids."""

    def __init__(self):
        self.last_sample = {}
        self.pending = {}
        self.stats = {}

    def on_book(self, book, signal, start):
        ts, symbol = book.ts_local_ns, book.symbol
        if ts < start:
            return
        for horizon in (1, 5, 30):
            key = (symbol, horizon)
            queue = self.pending.setdefault(key, deque())
            stats = self.stats.setdefault(key, [0.0] * 8)
            while queue and queue[0][0] <= ts:
                due, mid, prediction = queue.popleft()
                if ts - due > 1_000_000_000:
                    continue
                actual = (book.mid / mid - 1) * 1e4
                stats[0] += 1
                stats[1] += prediction
                stats[2] += actual
                stats[3] += prediction ** 2
                stats[4] += actual ** 2
                stats[5] += prediction * actual
                stats[6] += (prediction - actual) ** 2
                stats[7] += int(prediction * actual > 0)
        if ts - self.last_sample.get(symbol, -1_000_000_000) >= 1_000_000_000:
            self.last_sample[symbol] = ts
            prediction = signal.alpha_hat / book.mid * 1e4
            for horizon in (1, 5, 30):
                self.pending[(symbol, horizon)].append(
                    (ts + horizon * 1_000_000_000, book.mid, prediction)
                )

    def summary(self):
        result = {}
        for (symbol, horizon), values in self.stats.items():
            n, x, y, xx, yy, xy, error, correct = values
            denom = math.sqrt(max(0, n * xx - x * x) * max(0, n * yy - y * y))
            result[f"{symbol}:{horizon}s"] = {
                "samples": int(n), "correlation": (n * xy - x * y) / denom if denom else None,
                "mse_bps_squared": error / n if n else None,
                "zero_forecast_mse": yy / n if n else None,
                "same_sign_fraction": correct / n if n else None,
            }
        return result


def _file_events(path: Path, kind: str, start: int, end: int):
    rows = pq.read_table(path, filters=[
        ("ts_local_ns", ">=", start), ("ts_local_ns", "<", end),
    ]).to_pylist()
    for r in sorted(rows, key=lambda row: row["ts_local_ns"]):
        if kind == "books":
            event = BookSnapshot(
                r["symbol"], r["ts_exchange_ms"], r["ts_local_ns"],
                r["last_update_id"], [tuple(x) for x in json.loads(r["bids_json"])],
                [tuple(x) for x in json.loads(r["asks_json"])], r["mid"],
                r["spread"], r["micro_price"], r["obi_l1"], r["obi_l5"],
            )
        else:
            event = TradeEvent(
                r["symbol"], r["ts_exchange_ms"], r["ts_local_ns"],
                r["agg_trade_id"], r["price"], r["qty"], r["is_buyer_maker"],
            )
        yield (event.ts_local_ns, 0 if kind == "books" else 1, event)


def read_events(root: Path, start: int, end: int):
    """Merge overlapping files lazily using their timestamp statistics."""
    streams = []
    for kind in ("books", "trades"):
        entries = []
        for path in sorted((root / kind).rglob("*.parquet")):
            file = pq.ParquetFile(path)
            index = file.schema_arrow.get_field_index("ts_local_ns")
            stats = [
                file.metadata.row_group(i).column(index).statistics
                for i in range(file.metadata.num_row_groups)
            ]
            if not stats or any(s is None or not s.has_min_max for s in stats):
                raise ValueError(f"Missing timestamp statistics in {path}")
            low, high = min(s.min for s in stats), max(s.max for s in stats)
            if high >= start and low < end:
                entries.append((low, str(path), path))
        entries.sort()

        def merged(entries=entries, kind=kind):
            heap = []
            i = 0
            while i < len(entries) or heap:
                while i < len(entries) and (not heap or entries[i][0] <= heap[0][0]):
                    _, name, path = entries[i]
                    iterator = iter(_file_events(path, kind, start, end))
                    event = next(iterator, None)
                    if event is not None:
                        heapq.heappush(heap, (event[0], name, event, iterator))
                    i += 1
                if heap:
                    _, name, event, iterator = heapq.heappop(heap)
                    yield event
                    following = next(iterator, None)
                    if following is not None:
                        heapq.heappush(heap, (following[0], name, following, iterator))

        streams.append(merged())
    yield from heapq.merge(*streams, key=lambda e: (e[0], e[1]))


def compare(root: Path, config: Path, start: int, end: int) -> dict:
    feature_cfg, alpha_cfg, quote_cfg = _load_configs(config)
    alpha = LinearMicrostructureAlpha(alpha_cfg, feature_cfg)
    macro = default_normal_state("Offline comparison")
    runs = {}
    for name, cls, cap, side_edge in (
        ("legacy", LegacyMatcher, None, False),
        ("previous", PaperExecutionEngine, quote_cfg.max_notional_usd, False),
        ("corrected", PaperExecutionEngine, quote_cfg.max_notional_usd, True),
    ):
        spread = {}
        below_fee = {}

        def record_fill(fill, spread=spread, below_fee=below_fee):
            edge = (fill.mid_at_fill - fill.price) * fill.qty
            edge = edge if fill.side == "BUY" else -edge
            spread[fill.symbol] = spread.get(fill.symbol, 0.0) + edge
            if edge < fill.fee:
                below_fee[fill.symbol] = below_fee.get(fill.symbol, 0) + 1

        runs[name] = {
            "sim": cls(PaperSimConfig(
                maker_fee=quote_cfg.maker_fee, min_latency_ms=80, max_latency_ms=150,
                random_seed=7, max_position_notional_usd=cap,
                min_edge_bps=quote_cfg.min_edge_bps if side_edge else None,
            ), on_fill=record_fill),
            "quoter": AvellanedaStoikovQuoter(replace(quote_cfg, enforce_side_edge=side_edge)),
            "cancelled": False,
            "spread": spread,
            "below_fee": below_fee,
            "max_drawdown": 0.0,
            "max_notional": {},
        }
    mids = {}
    forecasts = ForecastDiagnostics()
    for ts, _, event in read_events(root, start - 60_000_000_000, end):
        is_book = isinstance(event, BookSnapshot)
        if is_book:
            mids[event.symbol] = event.mid
            signal = alpha.on_book(event)
            forecasts.on_book(event, signal, start)
        else:
            alpha.on_trade(event)
        for run in runs.values():
            sim = run["sim"]
            if is_book:
                sim.on_book(event)
            elif ts >= start:
                sim.on_trade(event)
            total = sum(sim.get_account_state(s).mark_to_market_pnl(m) for s, m in mids.items())
            tripped = run["quoter"].check_drawdown(total)
            run["max_drawdown"] = max(run["max_drawdown"], run["quoter"].drawdown)
            for sym, mid in mids.items():
                exposure = abs(sim.get_position(sym)) * mid
                run["max_notional"][sym] = max(run["max_notional"].get(sym, 0.0), exposure)
            if tripped:
                if not run["cancelled"]:
                    for symbol in quote_cfg.symbols:
                        sim.cancel_all(symbol, ts, risk_mode="DRAWDOWN")
                    run["cancelled"] = True
                continue
            if is_book and ts >= start:
                target = run["quoter"].on_tick(
                    event, signal, macro, sim.get_position(event.symbol), total
                )
                if target is not None:
                    sim.submit_quotes(target)
    result = {}
    for name, run in runs.items():
        sim = run["sim"]
        symbols = {}
        for sym, mid in mids.items():
            account = sim.get_account_state(sym)
            net = account.mark_to_market_pnl(mid)
            spread = run["spread"].get(sym, 0.0)
            symbols[sym] = {
                "net_mtm": net, "fees": account.fees_paid, "spread_pnl": spread,
                "inventory_pnl": net - spread + account.fees_paid,
                "fills": account.fill_count, "position": account.position,
                "max_notional": run["max_notional"].get(sym, 0.0),
                "fills_below_fee_at_mid": run["below_fee"].get(sym, 0),
                "edge_rejects": account.edge_rejects,
            }
        result[name] = {
            "symbols": symbols, "kill_tripped": run["quoter"].kill_switch_tripped,
            "max_portfolio_drawdown": run["max_drawdown"],
        }
    result["alpha_diagnostics"] = forecasts.summary()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    dates = [datetime.fromisoformat(x.replace("Z", "+00:00")) for x in (args.start, args.end)]
    if any(d.tzinfo is None for d in dates) or dates[0] >= dates[1]:
        parser.error("Start and end must be ordered timezone-aware timestamps")
    print(json.dumps(compare(args.market, args.config, *(int(d.timestamp() * 1e9) for d in dates)), indent=2))


if __name__ == "__main__":
    main()
