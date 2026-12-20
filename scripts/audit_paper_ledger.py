"""Report paper-ledger P&L from a local SQLite copy without changing it."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any


def audit_ledger(path: Path, since_ns: int | None = None) -> dict[str, Any]:
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        snapshots = conn.execute(
            "SELECT * FROM pnl_snapshots ORDER BY ts_ns, id"
        ).fetchall()
        fills = conn.execute("SELECT * FROM fills ORDER BY ts_fill_ns, id").fetchall()
    if since_ns is not None:
        snapshots = [r for r in snapshots if r["ts_ns"] >= since_ns]
        fills = [r for r in fills if r["ts_fill_ns"] >= since_ns]

    symbols = sorted({r["symbol"] for r in snapshots} | {r["symbol"] for r in fills})
    reports: dict[str, Any] = {}
    warnings: list[str] = []
    latest: dict[str, float] = {}
    portfolio_peak = portfolio_drawdown = 0.0
    for row in snapshots:
        latest[row["symbol"]] = row["net_pnl"]
        total = sum(latest.values())
        portfolio_peak = max(portfolio_peak, total)
        portfolio_drawdown = max(portfolio_drawdown, portfolio_peak - total)

    for symbol in symbols:
        rows = [r for r in snapshots if r["symbol"] == symbol]
        all_fills = [r for r in fills if r["symbol"] == symbol]
        if not rows:
            reports[symbol] = {"fill_count": len(all_fills), "snapshot": None}
            warnings.append(f"{symbol}: no P&L snapshots available")
            continue
        last = rows[-1]
        included = [r for r in all_fills if r["ts_fill_ns"] <= last["ts_ns"]]
        if len(included) != len(all_fills):
            warnings.append(f"{symbol}: fills after latest snapshot are excluded")
        if len(included) != last["fill_count"]:
            warnings.append(
                f"{symbol}: fill count differs from latest snapshot; "
                "possible restart or incomplete ledger. Reconciliation assumes a flat start."
            )
        position = cash = fees = spread = volume = 0.0
        for fill in included:
            notional = fill["price"] * fill["qty"]
            sign = 1 if fill["side"] == "BUY" else -1
            position += sign * fill["qty"]
            cash -= sign * notional + fill["fee"]
            fees += fill["fee"]
            spread += fill["spread_pnl"]
            volume += notional

        peak = drawdown = 0.0
        for row in rows:
            peak = max(peak, row["net_pnl"])
            drawdown = max(drawdown, peak - row["net_pnl"])

        markouts = {}
        for horizon in (1, 5, 30):
            valid = [r for r in included if r[f"markout_{horizon}s_bps"] is not None]
            weight = sum(r["price"] * r["qty"] for r in valid)
            markouts[f"{horizon}s"] = {
                "count": len(valid),
                "notional_weighted_bps": (
                    sum(r[f"markout_{horizon}s_bps"] * r["price"] * r["qty"] for r in valid)
                    / weight if weight else None
                ),
            }
        mtm = cash + position * last["mid"]
        reports[symbol] = {
            "snapshot_ts_ns": last["ts_ns"], "mid": last["mid"],
            "fill_count": len(included), "volume_usd": volume,
            "position": last["position"], "spread_pnl": last["spread_pnl"],
            "inventory_pnl": last["inventory_pnl"], "fees": last["fees"],
            "net_pnl": last["net_pnl"], "snapshot_max_drawdown": drawdown,
            "reconstructed_mtm": mtm,
            "reconciliation_difference": mtm - last["net_pnl"],
            "reconstructed_position": position, "reconstructed_fees": fees,
            "reconstructed_spread_pnl": spread, "markouts": markouts,
        }
    return {
        "symbols": reports,
        "latest_snapshot_net_pnl_sum": sum(latest.values()),
        "portfolio_snapshot_max_drawdown": portfolio_drawdown,
        "warnings": warnings,
        "notes": [
            "Snapshot totals use each symbol's latest recorded mark.",
            "Drawdown is sampled at snapshot times and may miss intraperiod losses.",
            "Reconstruction assumes the ledger starts flat; restarts can invalidate it.",
            "Markouts include only resolved horizons and are price-move diagnostics.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path, help="Local copy of paper_ledger.sqlite3")
    parser.add_argument("--since", help="Session start in ISO 8601 with timezone, e.g. 2026-12-18T18:29:10Z")
    args = parser.parse_args()
    since_ns = None
    if args.since:
        try:
            start = datetime.fromisoformat(args.since.replace("Z", "+00:00"))
            if start.tzinfo is None:
                raise ValueError("timezone required")
            since_ns = int(start.timestamp() * 1_000_000_000)
        except ValueError as exc:
            parser.error(f"Invalid --since timestamp: {exc}")
    print(json.dumps(audit_ledger(args.ledger, since_ns), indent=2))


if __name__ == "__main__":
    main()
