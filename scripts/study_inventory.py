"""Compare inventory skew policies on copied market data, with FIFO holding times."""

from __future__ import annotations

import argparse
import json
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from alpha_mm.core.events import BookSnapshot
from alpha_mm.execution.paper_sim import PaperExecutionEngine, PaperSimConfig
from alpha_mm.signals.alpha import LinearMicrostructureAlpha
from alpha_mm.signals.world_risk import default_normal_state
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter
from scripts.compare_paper_execution import LegacyMatcher, read_events
from scripts.replay_backtest import _load_configs


class InventoryRun:
    def __init__(self, cfg, skew, version="current"):
        self.quoter = AvellanedaStoikovQuoter(replace(
            cfg, inventory_skew_bps_at_limit=skew, enforce_side_edge=version == "current"
        ))
        self.maker_fee = cfg.maker_fee
        engine = LegacyMatcher if version == "legacy" else PaperExecutionEngine
        self.sim = engine(PaperSimConfig(
            maker_fee=cfg.maker_fee, min_latency_ms=80, max_latency_ms=150,
            random_seed=7, max_position_notional_usd=None if version == "legacy" else cfg.max_notional_usd,
            min_edge_bps=cfg.min_edge_bps if version == "current" else None,
        ), on_fill=self.on_fill)
        self.lots = {}
        self.closed_weight = self.hold_seconds_weighted = 0.0
        self.spread = self.fees = 0.0
        self.volume = 0.0
        self.wins = self.losses = self.flat_closes = 0
        self.fills = 0
        self.area = self.exposure = 0.0
        self.last_ts = None
        self.peak = self.max_dd = 0.0
        self.cancelled = False
        self.period_start = None
        self.periods = []

    def on_fill(self, fill):
        self.fills += 1
        self.fees += fill.fee
        self.volume += fill.price * fill.qty
        sign = 1 if fill.side == "BUY" else -1
        self.spread += sign * (fill.mid_at_fill - fill.price) * fill.qty
        lots = self.lots.setdefault(fill.symbol, deque())
        remaining = fill.qty
        realized = matched_total = 0.0
        while lots and lots[0][0] != sign and remaining > 1e-12:
            direction, qty, price, ts = lots[0]
            matched = min(qty, remaining)
            weight = matched * price
            self.closed_weight += weight
            self.hold_seconds_weighted += weight * (fill.ts_fill_ns - ts) / 1e9
            realized += (direction * (fill.price - price) - self.maker_fee * (price + fill.price)) * matched
            matched_total += matched
            remaining -= matched
            if qty - matched <= 1e-12:
                lots.popleft()
            else:
                lots[0] = (direction, qty - matched, price, ts)
        if matched_total > 1e-12:
            if realized > 1e-9:
                self.wins += 1
            elif realized < -1e-9:
                self.losses += 1
            else:
                self.flat_closes += 1
        if remaining > 1e-12:
            lots.append((sign, remaining, fill.price, fill.ts_fill_ns))

    def equity(self, mids):
        return sum(self.sim.get_account_state(s).mark_to_market_pnl(m) for s, m in mids.items())

    def advance(self, ts):
        if self.last_ts is not None:
            self.area += self.exposure * max(0, ts - self.last_ts) / 1e9
        self.last_ts = ts

    def snapshot(self, ts, mids):
        return (ts, self.equity(mids), self.spread, self.fees, self.fills,
                self.closed_weight, self.hold_seconds_weighted, self.area, self.volume,
                self.wins, self.losses, self.flat_closes)

    def begin(self, ts, mids):
        self.advance(ts)
        self.period_start = self.snapshot(ts, mids)
        self.peak = self.equity(mids)
        self.max_dd = 0.0

    def end(self, ts, mids):
        self.advance(ts)
        a, b = self.period_start, self.snapshot(ts, mids)
        duration = (b[0] - a[0]) / 1e9
        closed = b[5] - a[5]
        net, spread, fees = b[1] - a[1], b[2] - a[2], b[3] - a[3]
        volume = b[8] - a[8]
        self.periods.append({
            "net_pnl": net, "spread_pnl": spread, "fees": fees,
            "inventory_pnl": net - spread + fees, "fills": b[4] - a[4],
            "traded_notional_usd": volume,
            "net_pnl_pct_of_turnover": 100 * net / volume if volume else None,
            "winning_closes": b[9] - a[9], "losing_closes": b[10] - a[10],
            "flat_closes": b[11] - a[11],
            "mean_gross_inventory_usd": (b[7] - a[7]) / duration if duration else 0,
            "closed_entry_notional_usd": closed,
            "mean_fifo_hold_seconds": (b[6] - a[6]) / closed if closed else None,
            "max_drawdown": self.max_dd,
        })


def study(root, config, start, split, end):
    feature_cfg, alpha_cfg, cfg = _load_configs(config)
    alpha = LinearMicrostructureAlpha(alpha_cfg, feature_cfg)
    macro = default_normal_state("Offline inventory study")
    runs = {
        "legacy": InventoryRun(cfg, None, "legacy"),
        "previous": InventoryRun(cfg, None, "previous"),
        "current_as": InventoryRun(cfg, None),
    }
    for skew in (2.0, 5.0, 10.0):
        runs[f"normalized_{skew:g}bps"] = InventoryRun(cfg, skew)
    mids = {}
    started = split_done = False
    for ts, _, event in read_events(root, start - 60_000_000_000, end):
        if not started and ts >= start:
            for run in runs.values():
                run.begin(start, mids)
            started = True
        if started and not split_done and ts >= split:
            for run in runs.values():
                run.end(split, mids)
                run.begin(split, mids)
            split_done = True
        is_book = isinstance(event, BookSnapshot)
        if is_book:
            mids[event.symbol] = event.mid
            signal = alpha.on_book(event)
        else:
            alpha.on_trade(event)
        for run in runs.values():
            if started:
                run.advance(ts)
            if is_book:
                run.sim.on_book(event)
            elif started:
                run.sim.on_trade(event)
            total = run.equity(mids)
            if started:
                run.peak = max(run.peak, total)
                run.max_dd = max(run.max_dd, run.peak - total)
            if run.quoter.check_drawdown(total):
                if not run.cancelled:
                    for symbol in cfg.symbols:
                        run.sim.cancel_all(symbol, ts, "DRAWDOWN")
                    run.cancelled = True
            elif is_book and started:
                target = run.quoter.on_tick(event, signal, macro, run.sim.get_position(event.symbol), total)
                if target is not None:
                    run.sim.submit_quotes(target)
            if started:
                run.exposure = sum(abs(run.sim.get_position(s)) * m for s, m in mids.items())
    if not split_done:
        raise ValueError("Recording does not cover both study periods")
    for run in runs.values():
        run.end(end, mids)
    return {name: {"first_half": r.periods[0], "second_half": r.periods[1],
                   "kill_tripped": r.quoter.kill_switch_tripped} for name, r in runs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    for name in ("start", "split", "end"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    dates = [datetime.fromisoformat(getattr(args, n).replace("Z", "+00:00"))
             for n in ("start", "split", "end")]
    if any(d.tzinfo is None for d in dates) or not dates[0] < dates[1] < dates[2]:
        parser.error("Require ordered timezone-aware timestamps")
    print(json.dumps(study(args.market, args.config, *(int(d.timestamp() * 1e9) for d in dates)), indent=2))


if __name__ == "__main__":
    main()
