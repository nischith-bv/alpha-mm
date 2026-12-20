"""Attribute closed paper inventory to conditions observed at entry."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from alpha_mm.core.events import BookSnapshot
from alpha_mm.execution.paper_sim import PaperExecutionEngine, PaperSimConfig
from alpha_mm.signals.alpha import LinearMicrostructureAlpha
from alpha_mm.signals.world_risk import default_normal_state
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter, round_qty_step
from scripts.compare_paper_execution import read_events
from scripts.replay_backtest import _load_configs


class EntryAttribution:
    def __init__(self, split_ns):
        self.split_ns = split_ns
        self.signals = {}
        self.lots = defaultdict(deque)
        self.groups = defaultdict(lambda: [0, 0.0, 0.0, 0, 0.0])
        self.total_closed_pnl = 0.0
        self.closed_notional = 0.0
        self.fill_count = 0
        self.turnover = 0.0
        self.fees = self.spread = 0.0

    def on_fill(self, fill):
        self.fill_count += 1
        self.turnover += fill.price * fill.qty
        self.fees += fill.fee
        sign = 1 if fill.side == "BUY" else -1
        self.spread += sign * (fill.mid_at_fill - fill.price) * fill.qty
        remaining = fill.qty
        exit_fee_per_unit = fill.fee / fill.qty
        lots = self.lots[fill.symbol]
        while lots and lots[0]["sign"] != sign and remaining > 1e-12:
            lot = lots[0]
            qty = min(remaining, lot["qty"])
            notional = qty * lot["price"]
            pnl = qty * (lot["sign"] * (fill.price - lot["price"])
                         - lot["fee_per_unit"] - exit_fee_per_unit)
            seconds = (fill.ts_fill_ns - lot["ts"]) / 1e9
            hold = "<10s" if seconds < 10 else "10-60s" if seconds < 60 else "1-5m" if seconds < 300 else ">=5m"
            labels = {
                "all": "all", "symbol": fill.symbol, "entry_side": "BUY" if lot["sign"] > 0 else "SELL",
                "alpha_alignment": lot["alpha"], "volatility": lot["vol"],
                "flow_alignment": lot["flow"], "toxic": str(lot["toxic"]),
                "holding_time": hold, "entry_period": "early" if lot["ts"] < self.split_ns else "late",
            }
            for category, label in labels.items():
                key = f"{category}:{label}"
                row = self.groups[key]
                row[0] += 1
                row[1] += notional
                row[2] += pnl
                row[3] += int(pnl > 1e-9)
                row[4] += seconds * notional
            self.total_closed_pnl += pnl
            self.closed_notional += notional
            remaining -= qty
            lot["qty"] -= qty
            if lot["qty"] <= 1e-12:
                lots.popleft()
        if remaining > 1e-12:
            signal = self.signals.get(fill.symbol)
            alpha = sign * signal.alpha_hat / signal.mid * 1e4 if signal else 0.0
            vol = signal.sigma / signal.mid * 1e4 if signal else 0.0
            flow = sign * signal.trade_imbalance if signal else 0.0
            lots.append({
                "sign": sign, "qty": remaining, "price": fill.price, "ts": fill.ts_fill_ns,
                "fee_per_unit": exit_fee_per_unit,
                "alpha": "aligned" if alpha > 0.5 else "opposed" if alpha < -0.5 else "neutral",
                "vol": "<0.5bps/sqrt_s" if vol < 0.5 else "0.5-1" if vol < 1 else "1-2" if vol < 2 else ">=2",
                "flow": "aligned" if flow > 0.3 else "opposed" if flow < -0.3 else "neutral",
                "toxic": signal.toxic if signal else False,
            })

    def summary(self):
        return {
            key: {
                "matched_slices": n, "entry_notional": weight, "net_realized": pnl,
                "net_bps_of_entry": pnl / weight * 1e4 if weight else None,
                "winning_slice_fraction": wins / n if n else None,
                "mean_hold_seconds": seconds / weight if weight else None,
            }
            for key, (n, weight, pnl, wins, seconds) in sorted(self.groups.items())
        }


class VolatilityEntryQuoter(AvellanedaStoikovQuoter):
    """Research policy: at high volatility, quote only to reduce inventory."""

    def __init__(self, cfg, max_entry_vol):
        super().__init__(cfg)
        if max_entry_vol <= 0:
            raise ValueError("max_entry_vol must be positive")
        self.max_entry_vol = max_entry_vol

    def compute_quotes(self, book, signal, macro, position, total_pnl=0.0):
        target = super().compute_quotes(book, signal, macro, position, total_pnl)
        if book.mid <= 0 or signal.sigma / book.mid * 1e4 < self.max_entry_vol:
            return target
        spec = self._get_spec(book.symbol)
        qty = round_qty_step(abs(position), spec.step_size, spec.min_qty)
        bid_qty = min(target.bid_qty, qty) if position < 0 else 0.0
        ask_qty = min(target.ask_qty, qty) if position > 0 else 0.0
        return replace(
            target, bid_px=target.bid_px if bid_qty else None,
            ask_px=target.ask_px if ask_qty else None, bid_qty=bid_qty, ask_qty=ask_qty,
            reason=target.reason + "|HIGH_VOL_REDUCE_ONLY",
        )


def study(root, config, start, split, end, max_entry_vol=None):
    feature_cfg, alpha_cfg, cfg = _load_configs(config)
    alpha = LinearMicrostructureAlpha(alpha_cfg, feature_cfg)
    quoter = (AvellanedaStoikovQuoter(cfg) if max_entry_vol is None
              else VolatilityEntryQuoter(cfg, max_entry_vol))
    attribution = EntryAttribution(split)
    sim = PaperExecutionEngine(PaperSimConfig(
        maker_fee=cfg.maker_fee, min_latency_ms=80, max_latency_ms=150, random_seed=7,
        max_position_notional_usd=cfg.max_notional_usd, min_edge_bps=cfg.min_edge_bps,
    ), on_fill=attribution.on_fill)
    macro = default_normal_state("Offline entry study")
    mids = {}
    cancelled = False
    split_equity = None
    max_drawdown = max_gross_inventory = 0.0
    for ts, _, event in read_events(root, start - 60_000_000_000, end):
        if split_equity is None and ts >= split:
            split_equity = sum(sim.get_account_state(s).mark_to_market_pnl(mid) for s, mid in mids.items())
        is_book = isinstance(event, BookSnapshot)
        if is_book:
            mids[event.symbol] = event.mid
            signal = alpha.on_book(event)
            attribution.signals[event.symbol] = signal
            sim.on_book(event)
        else:
            alpha.on_trade(event)
            if ts >= start:
                sim.on_trade(event)
        total = sum(sim.get_account_state(s).mark_to_market_pnl(mid) for s, mid in mids.items())
        tripped = quoter.check_drawdown(total)
        max_drawdown = max(max_drawdown, quoter.drawdown)
        max_gross_inventory = max(
            max_gross_inventory, sum(abs(sim.get_position(s)) * mid for s, mid in mids.items())
        )
        if tripped:
            if not cancelled:
                for symbol in cfg.symbols:
                    sim.cancel_all(symbol, ts, "DRAWDOWN")
                cancelled = True
        elif is_book and ts >= start:
            target = quoter.on_tick(event, signal, macro, sim.get_position(event.symbol), total)
            if target is not None:
                sim.submit_quotes(target)
    final_mtm = sum(sim.get_account_state(s).mark_to_market_pnl(mid) for s, mid in mids.items())
    return {
        "final_mtm": final_mtm,
        "first_period_mtm": split_equity,
        "second_period_mtm": final_mtm - split_equity if split_equity is not None else None,
        "fills": attribution.fill_count, "turnover": attribution.turnover,
        "fees": attribution.fees, "spread_pnl": attribution.spread,
        "inventory_pnl": final_mtm - attribution.spread + attribution.fees,
        "max_drawdown": max_drawdown, "max_gross_inventory": max_gross_inventory,
        "net_pnl_pct_of_turnover": 100 * final_mtm / attribution.turnover if attribution.turnover else None,
        "closed_net_realized": attribution.total_closed_pnl,
        "groups": attribution.summary(),
        "open_lots": sum(len(lots) for lots in attribution.lots.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--max-entry-vol", type=float, help="Research-only bps/sqrt(second) entry cap")
    for name in ("start", "split", "end"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    dates = [datetime.fromisoformat(getattr(args, n).replace("Z", "+00:00"))
             for n in ("start", "split", "end")]
    if any(d.tzinfo is None for d in dates) or not dates[0] < dates[1] < dates[2]:
        parser.error("Require ordered timezone-aware timestamps")
    print(json.dumps(study(args.market, args.config, *(int(d.timestamp() * 1e9) for d in dates),
                           max_entry_vol=args.max_entry_vol), indent=2))


if __name__ == "__main__":
    main()
