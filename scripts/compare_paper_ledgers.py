"""Compare two completed SQLite backups over a common UTC window."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path


def report(path: Path, start: int, end: int) -> dict:
    if start >= end:
        raise ValueError("Start must precede end")
    # Immutable mode is for completed local backups only.
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            "SELECT * FROM pnl_snapshots WHERE ts_ns <= ? ORDER BY ts_ns, id", (end,)
        ).fetchall()
        fills = db.execute(
            "SELECT symbol, price, qty, fee FROM fills WHERE ts_fill_ns > ? AND ts_fill_ns <= ?",
            (start, end),
        ).fetchall()
    symbols = sorted({r["symbol"] for r in rows} | {r["symbol"] for r in fills})
    result = {}
    anchors = {}
    events = []
    for symbol in symbols:
        series = [r for r in rows if r["symbol"] == symbol]
        before = [r for r in series if r["ts_ns"] <= start]
        after = [r for r in series if r["ts_ns"] > start]
        if not before or not after:
            raise ValueError(f"{symbol}: snapshots must cover both ends of the window")
        anchor, last = before[-1], after[-1]
        if start - anchor["ts_ns"] > 60_000_000_000 or end - last["ts_ns"] > 60_000_000_000:
            raise ValueError(f"{symbol}: snapshot coverage is more than 60 seconds from a boundary")
        previous = anchor
        for row in after:
            if row["fill_count"] < previous["fill_count"]:
                raise ValueError(f"{symbol}: possible process reset inside the comparison window")
            if row["ts_ns"] - previous["ts_ns"] > 60_000_000_000:
                raise ValueError(f"{symbol}: snapshot gap inside the comparison window")
            events.append(row)
            previous = row
        anchors[symbol] = anchor
        symbol_fills = [f for f in fills if f["symbol"] == symbol]
        volume = sum(f["price"] * f["qty"] for f in symbol_fills)
        net = last["net_pnl"] - anchor["net_pnl"]
        result[symbol] = {
            "net_pnl": net, "spread_pnl": last["spread_pnl"] - anchor["spread_pnl"],
            "inventory_pnl": last["inventory_pnl"] - anchor["inventory_pnl"],
            "fees": last["fees"] - anchor["fees"], "fills": len(symbol_fills),
            "turnover": volume, "pnl_pct_of_turnover": 100 * net / volume if volume else None,
            "start_snapshot_ns": anchor["ts_ns"], "end_snapshot_ns": last["ts_ns"],
        }
    if not result:
        raise ValueError("No snapshots in ledger")
    latest = {s: r["net_pnl"] for s, r in anchors.items()}
    initial = sum(latest.values())
    peak, drawdown = initial, 0.0
    gross = {s: abs(r["position"]) * r["mid"] for s, r in anchors.items()}
    max_gross = sum(gross.values())
    for row in sorted(events, key=lambda r: (r["ts_ns"], r["id"])):
        latest[row["symbol"]] = row["net_pnl"]
        gross[row["symbol"]] = abs(row["position"]) * row["mid"]
        peak = max(peak, sum(latest.values()))
        drawdown = max(drawdown, peak - sum(latest.values()))
        max_gross = max(max_gross, sum(gross.values()))
    total = sum(r["net_pnl"] for r in result.values())
    volume = sum(r["turnover"] for r in result.values())
    return {
        "net_pnl": total, "spread_pnl": sum(r["spread_pnl"] for r in result.values()),
        "inventory_pnl": sum(r["inventory_pnl"] for r in result.values()),
        "fees": sum(r["fees"] for r in result.values()), "fills": len(fills),
        "turnover": volume, "pnl_pct_of_turnover": 100 * total / volume if volume else None,
        "snapshot_max_drawdown": drawdown, "snapshot_max_gross_inventory": max_gross,
        "symbols": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v1", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    dates = [datetime.fromisoformat(x.replace("Z", "+00:00")) for x in (args.start, args.end)]
    if any(d.tzinfo is None for d in dates):
        parser.error("Use timezone-aware timestamps")
    start, end = (int(d.timestamp() * 1e9) for d in dates)
    print(json.dumps({"v1": report(args.v1, start, end), "v2": report(args.v2, start, end)}, indent=2))


if __name__ == "__main__":
    main()
