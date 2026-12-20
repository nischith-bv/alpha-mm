"""Compare a copied paper ledger with copied market Parquet recordings."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def read_columns(root: Path, columns: list[str]) -> dict[str, object]:
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise ValueError(f"No Parquet files in {root}")
    table = pa.concat_tables([pq.read_table(p, columns=columns) for p in files])
    return table.to_pydict()


def analyze(ledger: Path, market: Path, since_ns: int) -> dict:
    # The input is a completed, local SQLite backup.
    with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        fills = db.execute(
            "SELECT * FROM fills WHERE ts_fill_ns >= ? ORDER BY ts_fill_ns, id", (since_ns,)
        ).fetchall()

    books = read_columns(market / "books", ["symbol", "ts_local_ns", "mid"])
    trades = read_columns(
        market / "trades", ["symbol", "ts_local_ns", "price", "qty", "is_buyer_maker"]
    )
    book_series = {}
    trade_lookup = {}
    for symbol in sorted(set(books["symbol"])):
        indices = [i for i, s in enumerate(books["symbol"]) if s == symbol]
        times = np.asarray([books["ts_local_ns"][i] for i in indices], dtype=np.int64)
        mids = np.asarray([books["mid"][i] for i in indices], dtype=float)
        order = np.argsort(times, kind="stable")
        book_series[symbol] = (times[order], mids[order])
    for sym, ts, px, qty, maker in zip(
        trades["symbol"], trades["ts_local_ns"], trades["price"], trades["qty"],
        trades["is_buyer_maker"],
    ):
        trade_lookup.setdefault((sym, ts), []).append((px, qty, maker))

    results = {}
    for symbol in sorted({f["symbol"] for f in fills}):
        symbol_fills = [f for f in fills if f["symbol"] == symbol]
        counts = {"at_price": 0, "through": 0, "unmatched": 0, "other": 0}
        wrong_direction = excess_volume = 0
        groups = {}
        for f in symbol_fills:
            matches = trade_lookup.get((symbol, f["ts_fill_ns"]), [])
            if len(matches) != 1:
                kind = "unmatched"
            else:
                px, qty, maker = matches[0]
                buy = f["side"] == "BUY"
                direction_ok = bool(maker) == buy
                if not direction_ok:
                    wrong_direction += 1
                if f["qty"] > qty + 1e-9:
                    excess_volume += 1
                distance = (f["price"] - px) * (1 if buy else -1)
                kind = "at_price" if abs(distance) <= 1e-9 else "through" if distance > 0 else "other"
            counts[kind] += 1
            g = groups.setdefault(kind, {"notional": 0.0, "edge": 0.0, "markout_30_sum": 0.0, "markout_weight": 0.0})
            notional = f["price"] * f["qty"]
            g["notional"] += notional
            g["edge"] += f["spread_pnl"]
            if f["markout_30s_bps"] is not None:
                g["markout_30_sum"] += f["markout_30s_bps"] * notional
                g["markout_weight"] += notional
        for g in groups.values():
            weight = g.pop("markout_weight")
            markout_sum = g.pop("markout_30_sum")
            g["weighted_30s_bps"] = markout_sum / weight if weight else None
        series = book_series.get(symbol)
        coverage = None
        if series is not None and len(series[0]):
            times, _ = series
            coverage = {
                "first_ns": int(times[0]), "last_ns": int(times[-1]),
                "largest_gap_seconds": float(np.diff(times).max() / 1e9) if len(times) > 1 else 0,
            }
        results[symbol] = {
            "fills": len(symbol_fills), "fill_types": counts,
            "wrong_aggressor": wrong_direction, "fill_qty_exceeds_trade_qty": excess_volume,
            "by_fill_type": groups, "book_coverage": coverage,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("market", type=Path)
    parser.add_argument("--since", required=True, help="ISO 8601 session start with timezone")
    args = parser.parse_args()
    start = datetime.fromisoformat(args.since.replace("Z", "+00:00"))
    if start.tzinfo is None:
        parser.error("--since requires a timezone")
    print(json.dumps(analyze(args.ledger, args.market, int(start.timestamp() * 1e9)), indent=2))


if __name__ == "__main__":
    main()
