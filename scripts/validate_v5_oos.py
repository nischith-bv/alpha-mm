"""Reproducible fixed-simulator validation script for v4 baseline vs v5 vol-gate thresholds.

Usage:
  python scripts/validate_v5_oos.py --data-dir data_v4_extracted/parquet --symbol SOLUSDT \
      --date date=2026-12-23 --start 2026-12-23T00:00:00+00:00 --end 2026-12-23T12:00:00+00:00
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

from alpha_mm.core.events import BookSnapshot, TradeEvent
from scripts.replay_backtest import _load_configs, run_replay


def load_window(data_dir: Path, symbol: str, date_dir: str, start_iso: str, end_iso: str):
    start_ns = int(datetime.fromisoformat(start_iso).timestamp() * 1e9)
    end_ns = int(datetime.fromisoformat(end_iso).timestamp() * 1e9)
    events = []
    for kind in ("books", "trades"):
        for path in sorted((data_dir / kind / date_dir).rglob("*.parquet")):
            pf = pq.ParquetFile(path)
            idx = pf.schema_arrow.get_field_index("ts_local_ns")
            stats = [pf.metadata.row_group(i).column(idx).statistics for i in range(pf.num_row_groups)]
            lo = min((s.min for s in stats if s and s.min is not None), default=None)
            hi = max((s.max for s in stats if s and s.max is not None), default=None)
            if lo is None or hi < start_ns or lo >= end_ns:
                continue
            tbl = pq.read_table(
                path,
                filters=[("symbol", "==", symbol), ("ts_local_ns", ">=", start_ns), ("ts_local_ns", "<", end_ns)],
            )
            for r in tbl.to_pylist():
                if kind == "books":
                    bids = [tuple(x) for x in json.loads(r["bids_json"])[:5]]
                    asks = [tuple(x) for x in json.loads(r["asks_json"])[:5]]
                    if not bids or not asks:
                        continue
                    events.append((r["ts_local_ns"], 0, BookSnapshot(
                        symbol, r["ts_exchange_ms"], r["ts_local_ns"], r["last_update_id"],
                        bids, asks, r["mid"], r["spread"], r["micro_price"], r["obi_l1"], r["obi_l5"],
                    )))
                else:
                    events.append((r["ts_local_ns"], 1, TradeEvent(
                        symbol, r["ts_exchange_ms"], r["ts_local_ns"], r["agg_trade_id"],
                        r["price"], r["qty"], r["is_buyer_maker"],
                    )))
    events.sort(key=lambda x: (x[0], x[1]))
    return events


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("config/v5.yaml"))
    p.add_argument("--symbol", default="SOLUSDT")
    p.add_argument("--date", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--warmup-sec", type=int, default=300)
    args = p.parse_args()

    f_cfg, a_cfg, q_cfg = _load_configs(args.config)
    events = load_window(args.data_dir, args.symbol, args.date, args.start, args.end)
    tw_ns = int(datetime.fromisoformat(args.start).timestamp() * 1e9) + args.warmup_sec * 1_000_000_000
    print(f"Loaded {len(events):,} events for {args.symbol} ({args.start} -> {args.end})")

    variants = [
        ("v4_control", replace(q_cfg, max_entry_sigma_bps_by_symbol={}, vol_gate_fast_ret_bps=None, min_requote_qty_frac=0.0)),
        ("v5_sig_1.5", replace(q_cfg, max_entry_sigma_bps_by_symbol={args.symbol: 1.5})),
        ("v5_sig_2.0", replace(q_cfg, max_entry_sigma_bps_by_symbol={args.symbol: 2.0})),
        ("v5_sig_2.5", replace(q_cfg, max_entry_sigma_bps_by_symbol={args.symbol: 2.5})),
    ]
    for label, qc in variants:
        r = run_replay(
            events=events, symbol=args.symbol, feature_cfg=f_cfg, alpha_cfg=a_cfg,
            quoter_cfg=qc, trading_start_ns=tw_ns, min_latency_ms=80.0, max_latency_ms=150.0, random_seed=7,
        )
        print(
            f"  {label:<12} fills={r['fills']:>3} net=${r['total_pnl']:>+7.2f} "
            f"spr=${r['spread_pnl']:>+6.2f} inv=${r['inventory_pnl']:>+6.2f} fees=${r['fees']:>5.2f} "
            f"max_pos={r['max_abs_pos']:.3f}"
        )


if __name__ == "__main__":
    main()
