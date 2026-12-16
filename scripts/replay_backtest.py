from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from alpha_mm.analytics.markouts import MarkoutTracker
from alpha_mm.core.events import BookSnapshot, FillEvent, MacroRiskState, TargetQuotes, TradeEvent
from alpha_mm.execution.paper_sim import PaperExecutionEngine, PaperSimConfig
from alpha_mm.signals.alpha import (
    FEATURE_NAMES,
    LinearAlphaConfig,
    LinearMicrostructureAlpha,
    ZeroAlphaModel,
    extract_feature_array,
)
from alpha_mm.signals.features import FeatureConfig, FeatureEngine
from alpha_mm.signals.world_risk import default_normal_state
from alpha_mm.strategy.quoter import AvellanedaStoikovQuoter, QuoterConfig, SymbolSpec


def _parse_book_levels(row: dict[str, Any], side: str) -> list[tuple[float, float]]:
    """
    Parse L2 levels from nested list/ndarray columns ('bids'/'asks'), JSON string columns
    ('bids'/'asks' or 'bids_json'/'asks_json'), or flattened columns ('bid_px_0'/'bid_px_1').
    """
    for key in (side, f"{side}_json"):
        if key in row and row[key] is not None:
            raw = row[key]
            if isinstance(raw, float) and math.isnan(raw):
                continue
            if isinstance(raw, str):
                raw = json.loads(raw)
            if isinstance(raw, np.ndarray):
                raw = raw.tolist()
            levels: list[tuple[float, float]] = []
            for item in raw:
                if isinstance(item, dict):
                    px = item.get("price", item.get("px"))
                    qty = item.get("qty", item.get("size"))
                    if px is not None and qty is not None:
                        levels.append((float(px), float(qty)))
                else:
                    levels.append((float(item[0]), float(item[1])))
            if levels:
                return levels

    prefix = "bid" if side == "bids" else "ask"
    levels = []
    start_idx = 0 if f"{prefix}_px_0" in row else 1
    idx = start_idx
    while f"{prefix}_px_{idx}" in row and f"{prefix}_qty_{idx}" in row:
        px = row[f"{prefix}_px_{idx}"]
        qty = row[f"{prefix}_qty_{idx}"]
        if (
            px is not None
            and qty is not None
            and not math.isnan(float(px))
            and not math.isnan(float(qty))
        ):
            levels.append((float(px), float(qty)))
        idx += 1
    return levels


def _read_partitioned_df(root: Path, symbol: str) -> pd.DataFrame:
    """Read a Hive-partitioned Parquet directory or file with symbol predicate pushdown."""
    try:
        table = pq.read_table(root, partitioning="hive", filters=[("symbol", "==", symbol)])
    except Exception:
        table = pq.read_table(root, partitioning="hive")
    df = table.to_pandas()
    if "symbol" in df.columns:
        df = df[df["symbol"] == symbol]
    return df


def load_parquet_stream(
    data_dir: Path,
    symbol: str,
) -> list[tuple[int, int, BookSnapshot | TradeEvent]]:
    """
    Load and chronologically merge recorded L2 book and aggTrade Parquet files.

    Supports both Hive-partitioned (`<dir>/books/date=...`, `<dir>/trades/date=...`)
    and arbitrary nested `.parquet` layouts. Returns tuples of (ts_local_ns, priority, event)
    where priority 0 = BookSnapshot and priority 1 = TradeEvent on exact timestamp ties.
    """
    base = data_dir / "parquet" if (data_dir / "parquet" / "books").is_dir() else data_dir
    books_dir = base / "books"
    trades_dir = base / "trades"

    if books_dir.is_dir():
        book_dfs = [_read_partitioned_df(books_dir, symbol)]
        trade_dfs = [_read_partitioned_df(trades_dir, symbol)] if trades_dir.is_dir() else []
    else:
        all_parquet = sorted(data_dir.rglob("*.parquet"))
        if not all_parquet:
            raise FileNotFoundError(f"No .parquet files found under {data_dir.resolve()}")
        book_dfs = []
        trade_dfs = []
        for path in all_parquet:
            cols = set(pq.read_schema(path).names)
            if "is_buyer_maker" in cols or "agg_trade_id" in cols:
                trade_dfs.append(_read_partitioned_df(path, symbol))
            elif "bids" in cols or "bids_json" in cols or "bid_px_0" in cols or "mid" in cols:
                book_dfs.append(_read_partitioned_df(path, symbol))

    if not book_dfs:
        raise FileNotFoundError(f"No L2 book Parquet data found under {data_dir.resolve()}")

    events: list[tuple[int, int, BookSnapshot | TradeEvent]] = []

    for df in book_dfs:
        for row in df.to_dict(orient="records"):
            bids = _parse_book_levels(row, "bids")
            asks = _parse_book_levels(row, "asks")
            if not bids or not asks:
                continue
            ts_ex_ms = int(row["ts_exchange_ms"])
            raw_local = row.get("ts_local_ns")
            ts_local = (
                int(raw_local)
                if raw_local is not None
                and not (isinstance(raw_local, float) and math.isnan(raw_local))
                else ts_ex_ms * 1_000_000
            )
            snap = BookSnapshot(
                symbol=symbol,
                ts_exchange_ms=ts_ex_ms,
                ts_local_ns=ts_local,
                last_update_id=int(row.get("last_update_id", 0)),
                bids=bids,
                asks=asks,
                mid=float(row["mid"]),
                spread=float(row["spread"]),
                micro_price=float(row["micro_price"]),
                obi_l1=float(row["obi_l1"]),
                obi_l5=float(row["obi_l5"]),
            )
            events.append((ts_local, 0, snap))

    for df in trade_dfs:
        for row in df.to_dict(orient="records"):
            ts_ex_ms = int(row["ts_exchange_ms"])
            raw_local = row.get("ts_local_ns")
            ts_local = (
                int(raw_local)
                if raw_local is not None
                and not (isinstance(raw_local, float) and math.isnan(raw_local))
                else ts_ex_ms * 1_000_000
            )
            trade = TradeEvent(
                symbol=symbol,
                ts_exchange_ms=ts_ex_ms,
                ts_local_ns=ts_local,
                agg_trade_id=int(row.get("agg_trade_id", 0)),
                price=float(row["price"]),
                qty=float(row["qty"]),
                is_buyer_maker=bool(row["is_buyer_maker"]),
            )
            events.append((ts_local, 1, trade))

    events.sort(key=lambda x: (x[0], x[1]))
    return events


class _ReplayExecutionBridge:
    """Direct synchronous bridge to Night 2 PaperExecutionEngine and MarkoutTracker."""

    def __init__(self, maker_fee: float, latency_ms: float) -> None:
        self.tracker = MarkoutTracker(db_path=":memory:")
        self.fill_count: int = 0
        sim_cfg = PaperSimConfig(
            maker_fee=maker_fee,
            latency_ms=latency_ms,
            post_only=True,
        )
        self.sim = PaperExecutionEngine(config=sim_cfg, on_fill=self._on_fill)

    def _on_fill(self, fill: FillEvent) -> None:
        self.fill_count += 1
        self.tracker.on_fill(fill)

    def on_book(self, book: BookSnapshot) -> None:
        self.sim.on_book(book)
        self.tracker.on_book(book)

    def on_trade(self, trade: TradeEvent) -> list[FillEvent]:
        return self.sim.on_trade(trade)

    def submit_quotes(self, quotes: TargetQuotes, risk_mode: str = "NORMAL") -> None:
        self.sim.submit_quotes(quotes, risk_mode=risk_mode)

    def get_position(self, symbol: str) -> float:
        return self.sim.get_position(symbol)

    def get_total_pnl(self, symbol: str, mid: float) -> float:
        return self.sim.get_account_state(symbol).mark_to_market_pnl(mid)

    def summary(self, symbol: str, last_mid: float) -> dict[str, Any]:
        report: dict[str, Any] = dict(self.tracker.summary(symbol))
        acct = self.sim.get_account_state(symbol)
        pnl_state = self.tracker.get_pnl_state(symbol)
        mtm_pnl = round(acct.mark_to_market_pnl(last_mid), 6)
        report.setdefault("total_pnl", mtm_pnl)
        report.setdefault("spread_pnl", round(pnl_state.spread_pnl, 6))
        report.setdefault("inventory_pnl", round(pnl_state.inventory_pnl, 6))
        report.setdefault("fees", round(pnl_state.fees, 6))
        report.update(
            {
                "mtm_pnl_sim": mtm_pnl,
                "final_position": round(acct.position, 6),
                "orders_placed": acct.orders_placed,
                "orders_cancelled": acct.orders_cancelled,
                "post_only_rejects": acct.post_only_rejects,
            }
        )
        return report

    def close(self) -> None:
        self.tracker.close()


def run_replay(
    events: list[tuple[int, int, BookSnapshot | TradeEvent]],
    symbol: str,
    feature_cfg: FeatureConfig,
    alpha_cfg: LinearAlphaConfig | None,
    quoter_cfg: QuoterConfig,
    latency_ms: float = 100.0,
    use_zero_alpha: bool = False,
) -> dict[str, Any]:
    """Run a single-pass FIFO queue + latency replay over recorded events."""
    engine = FeatureEngine(feature_cfg)
    alpha_model = (
        ZeroAlphaModel(feature_engine=engine)
        if use_zero_alpha
        else LinearMicrostructureAlpha(alpha_config=alpha_cfg, feature_engine=engine)
    )
    quoter = AvellanedaStoikovQuoter(quoter_cfg)
    bridge = _ReplayExecutionBridge(maker_fee=quoter_cfg.maker_fee, latency_ms=latency_ms)
    macro: MacroRiskState = default_normal_state("Offline replay NORMAL")

    quote_updates = 0
    last_mid = 0.0
    max_abs_pos = 0.0

    try:
        for _, _, ev in events:
            if isinstance(ev, TradeEvent):
                alpha_model.on_trade(ev)
                bridge.on_trade(ev)
            else:
                last_mid = ev.mid
                bridge.on_book(ev)
                signal = alpha_model.on_book(ev)
                pos = bridge.get_position(symbol)
                max_abs_pos = max(max_abs_pos, abs(pos))
                total_pnl = bridge.get_total_pnl(symbol, ev.mid)
                target = quoter.on_tick(
                    book=ev,
                    signal=signal,
                    macro=macro,
                    position=pos,
                    total_pnl=total_pnl,
                )
                if target is not None:
                    bridge.submit_quotes(target, risk_mode=macro.risk_mode)
                    quote_updates += 1

        report = bridge.summary(symbol, last_mid)
        report.update(
            {
                "symbol": symbol,
                "fills": bridge.fill_count,
                "quote_updates": quote_updates,
                "max_abs_pos": round(max_abs_pos, 4),
                "kill_switch_tripped": quoter.kill_switch_tripped,
            }
        )
        return report
    finally:
        bridge.close()


def fit_ridge_alpha_walkforward(
    events: list[tuple[int, int, BookSnapshot | TradeEvent]],
    feature_cfg: FeatureConfig,
    horizon_sec: float = 5.0,
    train_frac: float = 0.70,
    ridge_alpha: float = 100.0,
    max_alpha_bps: float = 3.0,
) -> tuple[LinearAlphaConfig, dict[str, float]]:
    """
    Chronological train/validation split fitting Ridge regression from microstructure
    features to forward mid-price return (bps) at t + horizon_sec without future leakage.
    """
    engine = FeatureEngine(feature_cfg)
    ts_list: list[int] = []
    mid_list: list[float] = []
    feat_rows: list[list[float]] = []

    for _, _, ev in events:
        if isinstance(ev, TradeEvent):
            engine.on_trade(ev)
        else:
            fv = engine.on_book(ev)
            ts_list.append(fv.ts_local_ns)
            mid_list.append(fv.mid)
            feat_rows.append(extract_feature_array(fv))

    ts_arr = np.asarray(ts_list, dtype=np.int64)
    mid_arr = np.asarray(mid_list, dtype=np.float64)
    X_all = np.asarray(feat_rows, dtype=np.float64)

    horizon_ns = int(horizon_sec * 1e9)
    future_idx = np.searchsorted(ts_arr, ts_arr + horizon_ns, side="left")
    valid = future_idx < len(ts_arr)
    X = X_all[valid]
    y_bps = ((mid_arr[future_idx[valid]] - mid_arr[valid]) / mid_arr[valid]) * 1e4

    split = int(len(X) * train_frac)
    if split < 100 or (len(X) - split) < 50:
        raise ValueError(f"Insufficient samples for walk-forward fit: {len(X)} valid rows")

    X_train, y_train = X[:split], y_bps[:split]
    X_oos, y_oos = X[split:], y_bps[split:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)

    model = Ridge(alpha=ridge_alpha)
    model.fit(X_train_s, y_train)

    # Fold StandardScaler back into raw feature space so live inference needs no sklearn
    raw_coef = model.coef_ / np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    raw_intercept = float(model.intercept_ - np.dot(raw_coef, scaler.mean_))

    pred_oos = np.clip(X_oos @ raw_coef + raw_intercept, -max_alpha_bps, max_alpha_bps)
    oos_corr = float(np.corrcoef(pred_oos, y_oos)[0, 1]) if np.std(pred_oos) > 0 else 0.0
    oos_r2 = float(
        1.0
        - np.sum((y_oos - pred_oos) ** 2)
        / max(np.sum((y_oos - np.mean(y_oos)) ** 2), 1e-12)
    )

    calibrated = LinearAlphaConfig(
        max_alpha_bps=max_alpha_bps,
        intercept_bps=raw_intercept,
        weights={name: float(w) for name, w in zip(FEATURE_NAMES, raw_coef)},
    )
    metrics = {
        "train_rows": float(len(X_train)),
        "oos_rows": float(len(X_oos)),
        "oos_ic_corr": oos_corr,
        "oos_r2": oos_r2,
    }
    return calibrated, metrics


def _load_configs(config_path: Path) -> tuple[FeatureConfig, LinearAlphaConfig, QuoterConfig]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    f_raw = raw.get("signals", {})
    a_raw = raw.get("alpha", {})
    s_raw = raw.get("strategy", {})

    feature_cfg = FeatureConfig(**{k: v for k, v in f_raw.items() if hasattr(FeatureConfig, k)})
    alpha_cfg = LinearAlphaConfig(
        max_alpha_bps=float(a_raw.get("max_alpha_bps", 3.0)),
        intercept_bps=float(a_raw.get("intercept_bps", 0.0)),
        weights=dict(a_raw.get("weights", LinearAlphaConfig().weights)),
    )
    sym_specs = {
        sym: SymbolSpec(
            tick_size=float(v["tick_size"]),
            step_size=float(v["step_size"]),
            min_qty=float(v["min_qty"]),
        )
        for sym, v in s_raw.get("symbols", {}).items()
    }
    q_kwargs = {k: v for k, v in s_raw.items() if hasattr(QuoterConfig, k) and k != "symbols"}
    if sym_specs:
        q_kwargs["symbols"] = sym_specs
    quoter_cfg = QuoterConfig(**q_kwargs)
    return feature_cfg, alpha_cfg, quoter_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Parquet replay & walk-forward tuning")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with Parquet files")
    parser.add_argument("--symbol", type=str, default="SOLUSDT")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--mode", choices=["replay", "walkforward"], default="replay")
    parser.add_argument("--latency-ms", type=float, default=100.0)
    parser.add_argument("--horizon-sec", type=float, default=5.0)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--save-weights", type=Path, default=None)
    args = parser.parse_args()

    feature_cfg, alpha_cfg, quoter_cfg = _load_configs(args.config)
    events = load_parquet_stream(args.data_dir, args.symbol)
    print(f"Loaded {len(events):,} merged events for {args.symbol}")

    if args.mode == "replay":
        base = run_replay(
            events,
            args.symbol,
            feature_cfg,
            alpha_cfg,
            quoter_cfg,
            latency_ms=args.latency_ms,
            use_zero_alpha=True,
        )
        skew = run_replay(
            events,
            args.symbol,
            feature_cfg,
            alpha_cfg,
            quoter_cfg,
            latency_ms=args.latency_ms,
            use_zero_alpha=False,
        )
        print("\n=== Baseline (Pure Avellaneda-Stoikov, alpha=0) ===")
        print(json.dumps(base, indent=2, default=str))
        print("\n=== Alpha-Skewed (A-S + Cartea-Jaimungal) ===")
        print(json.dumps(skew, indent=2, default=str))
        return

    # Walk-forward Ridge calibration + OOS parameter sweep
    calibrated, fit_metrics = fit_ridge_alpha_walkforward(
        events=events,
        feature_cfg=feature_cfg,
        horizon_sec=args.horizon_sec,
        train_frac=args.train_frac,
        max_alpha_bps=alpha_cfg.max_alpha_bps,
    )
    print("\n=== Ridge Walk-Forward Fit Metrics ===")
    print(json.dumps(fit_metrics, indent=2))
    print("Fitted weights:", json.dumps(calibrated.weights, indent=2))
    if args.save_weights is not None:
        calibrated.to_json(args.save_weights)
        print(f"Saved calibrated weights -> {args.save_weights}")

    # Evaluate grid strictly on out-of-sample tail events
    oos_start = int(len(events) * args.train_frac)
    oos_events = events[oos_start:]
    print(f"\n=== OOS Parameter Sweep ({len(oos_events):,} events) ===")
    for gamma, min_edge_bps, tox_thresh in itertools.product(
        [0.10, 0.25, 0.50], [0.25, 0.50, 1.00], [0.65, 0.80]
    ):
        f_cfg = replace(feature_cfg, toxicity_trade_imb_thresh=tox_thresh)
        q_cfg = replace(quoter_cfg, gamma=gamma, min_edge_bps=min_edge_bps)
        res = run_replay(
            oos_events, args.symbol, f_cfg, calibrated, q_cfg, latency_ms=args.latency_ms
        )
        pnl_val = float(res.get("mtm_pnl_sim", res.get("total_pnl", 0.0)))
        print(
            f"gamma={gamma:<4} edge={min_edge_bps:<4} tox={tox_thresh:<4} | "
            f"fills={res['fills']:<5} pnl={pnl_val:+.4f} "
            f"max_pos={res['max_abs_pos']}"
        )


if __name__ == "__main__":
    main()