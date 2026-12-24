from __future__ import annotations

import heapq
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from alpha_mm.core.events import BookSnapshot, FillEvent

NS_PER_SEC = 1_000_000_000
DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 30)


@dataclass
class HorizonStats:
    """Running markout statistics for a single (symbol, horizon_s)."""

    horizon_s: int
    count: int = 0
    sum_markout_px: float = 0.0
    sum_markout_bps: float = 0.0
    sum_weighted_bps: float = 0.0
    sum_notional: float = 0.0
    positive_count: int = 0

    def update(self, markout_px: float, markout_bps: float, notional: float) -> None:
        self.count += 1
        self.sum_markout_px += markout_px
        self.sum_markout_bps += markout_bps
        self.sum_weighted_bps += markout_bps * notional
        self.sum_notional += notional
        if markout_px > 0.0:
            self.positive_count += 1

    @property
    def mean_px(self) -> float:
        return self.sum_markout_px / self.count if self.count > 0 else 0.0

    @property
    def mean_bps(self) -> float:
        return self.sum_markout_bps / self.count if self.count > 0 else 0.0

    @property
    def notional_weighted_bps(self) -> float:
        return self.sum_weighted_bps / self.sum_notional if self.sum_notional > 0.0 else 0.0

    @property
    def positive_rate(self) -> float:
        return self.positive_count / self.count if self.count > 0 else 0.0


@dataclass
class SymbolPnLState:
    """Live decomposed P&L state for a single symbol."""

    symbol: str
    position: float = 0.0
    cash: float = 0.0           # Net cash (after fees)
    spread_pnl: float = 0.0
    inventory_pnl: float = 0.0
    fees: float = 0.0
    last_mid: float | None = None
    last_ts_ns: int = 0
    fill_count: int = 0
    buy_volume: float = 0.0
    sell_volume: float = 0.0

    @property
    def net_pnl(self) -> float:
        return self.spread_pnl + self.inventory_pnl - self.fees

    @property
    def mtm_pnl(self) -> float:
        if self.last_mid is None:
            return self.cash
        return self.cash + self.position * self.last_mid


@dataclass(order=True)
class _PendingMarkout:
    """Scheduled future markout evaluation for a recorded fill."""

    due_ts_ns: int
    seq: int
    fill_row_id: int = field(compare=False)
    symbol: str = field(compare=False)
    side: Literal["BUY", "SELL"] = field(compare=False)
    fill_px: float = field(compare=False)
    qty: float = field(compare=False)
    horizon_s: int = field(compare=False)


class MarkoutTracker:
    """Tracks +1s/+5s/+30s post-fill markouts, Spread/Inventory/Fee P&L, and SQLite ledger."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        horizons_s: tuple[int, ...] = DEFAULT_HORIZONS,
        commit_every: int = 50,
    ) -> None:
        if set(horizons_s) - {1, 5, 30}:
            raise ValueError("Supported persisted horizons are subsets of (1, 5, 30).")

        self.db_path = str(db_path)
        self.horizons_s = tuple(sorted(horizons_s))
        self.commit_every = max(1, commit_every)

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._configure_db()
        self._init_schema()

        self._pnl: dict[str, SymbolPnLState] = {}
        self._markout_stats: dict[str, dict[int, HorizonStats]] = {}
        self._pending_by_symbol: dict[str, list[_PendingMarkout]] = {}
        self._seq = 0
        self._uncommitted_writes = 0

    def __enter__(self) -> MarkoutTracker:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Public event ingestion
    # ------------------------------------------------------------------

    def on_fill(self, fill: FillEvent) -> int:
        """Record a fill, update decomposed P&L, and schedule +1s/+5s/+30s markouts."""
        state = self._ensure_symbol(fill.symbol)

        # 1. Mark pre-existing inventory from previous mid to mid_at_fill
        if state.last_mid is not None and state.position != 0.0:
            state.inventory_pnl += state.position * (fill.mid_at_fill - state.last_mid)

        # 2. Compute instantaneous Spread P&L relative to mid_at_fill
        notional = fill.price * fill.qty
        if fill.side == "BUY":
            spread_pnl = fill.qty * (fill.mid_at_fill - fill.price)
            state.position += fill.qty
            state.cash -= notional + fill.fee
            state.buy_volume += fill.qty
        else:
            spread_pnl = fill.qty * (fill.price - fill.mid_at_fill)
            state.position -= fill.qty
            state.cash += notional - fill.fee
            state.sell_volume += fill.qty

        state.spread_pnl += spread_pnl
        state.fees += fill.fee
        state.last_mid = fill.mid_at_fill
        state.last_ts_ns = fill.ts_fill_ns
        state.fill_count += 1

        # 3. Persist fill to SQLite
        cur = self._conn.execute(
            """
            INSERT INTO fills (
                symbol, order_id, side, price, qty, fee, mid_at_fill,
                spread_pnl, queue_ahead_start, risk_mode, ts_fill_ns
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fill.symbol,
                fill.order_id,
                fill.side,
                fill.price,
                fill.qty,
                fill.fee,
                fill.mid_at_fill,
                spread_pnl,
                fill.queue_ahead_start,
                fill.risk_mode,
                fill.ts_fill_ns,
            ),
        )
        fill_row_id = int(cur.lastrowid)
        self._last_fill_row_id = fill_row_id
        self._mark_write()

        # 4. Schedule markout checks for each horizon
        heap = self._pending_by_symbol[fill.symbol]
        for h in self.horizons_s:
            self._seq += 1
            heapq.heappush(
                heap,
                _PendingMarkout(
                    due_ts_ns=fill.ts_fill_ns + h * NS_PER_SEC,
                    seq=self._seq,
                    fill_row_id=fill_row_id,
                    symbol=fill.symbol,
                    side=fill.side,
                    fill_px=fill.price,
                    qty=fill.qty,
                    horizon_s=h,
                ),
            )

        return fill_row_id

    def on_book(self, snapshot: BookSnapshot) -> int:
        """Update inventory mark-to-market and resolve any matured markouts.

        Returns the number of markout evaluations resolved on this tick.
        """
        return self.on_mid(snapshot.symbol, snapshot.mid, snapshot.ts_local_ns)

    def on_mid(self, symbol: str, mid: float, ts_local_ns: int) -> int:
        """Update inventory P&L and resolve matured markouts using a mid price."""
        if mid <= 0.0:
            return 0

        state = self._ensure_symbol(symbol)
        if state.last_mid is not None and state.position != 0.0:
            state.inventory_pnl += state.position * (mid - state.last_mid)
        state.last_mid = mid
        state.last_ts_ns = ts_local_ns

        heap = self._pending_by_symbol[symbol]
        resolved = 0

        while heap and heap[0].due_ts_ns <= ts_local_ns:
            item = heapq.heappop(heap)
            if item.side == "BUY":
                markout_px = mid - item.fill_px
            else:
                markout_px = item.fill_px - mid

            markout_bps = (markout_px / item.fill_px) * 10_000.0 if item.fill_px > 0.0 else 0.0
            notional = item.fill_px * item.qty

            self._markout_stats[symbol][item.horizon_s].update(markout_px, markout_bps, notional)
            self._persist_markout(item.fill_row_id, item.horizon_s, markout_px, markout_bps)
            resolved += 1

        return resolved

    def record_snapshot(self, symbol: str, ts_ns: int, risk_mode: str = "NORMAL") -> None:
        """Persist a point-in-time P&L decomposition snapshot to SQLite."""
        state = self._ensure_symbol(symbol)
        mid = state.last_mid if state.last_mid is not None else 0.0
        self._conn.execute(
            """
            INSERT INTO pnl_snapshots (
                ts_ns, symbol, mid, position, cash, spread_pnl,
                inventory_pnl, fees, net_pnl, fill_count, risk_mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_ns,
                symbol,
                mid,
                state.position,
                state.cash,
                state.spread_pnl,
                state.inventory_pnl,
                state.fees,
                state.net_pnl,
                state.fill_count,
                risk_mode,
            ),
        )
        self._mark_write()

    # ------------------------------------------------------------------
    # Queries & lifecycle
    # ------------------------------------------------------------------

    def get_pnl_state(self, symbol: str) -> SymbolPnLState:
        return self._ensure_symbol(symbol)

    def get_markout_stats(self, symbol: str) -> dict[int, HorizonStats]:
        self._ensure_symbol(symbol)
        return dict(self._markout_stats[symbol])

    def summary(self, symbol: str) -> dict[str, object]:
        """Return a JSON-serializable telemetry summary for CLI or dashboard use."""
        state = self._ensure_symbol(symbol)
        stats = self._markout_stats[symbol]
        return {
            "symbol": symbol,
            "position": state.position,
            "last_mid": state.last_mid,
            "fill_count": state.fill_count,
            "buy_volume": state.buy_volume,
            "sell_volume": state.sell_volume,
            "spread_pnl": state.spread_pnl,
            "inventory_pnl": state.inventory_pnl,
            "fees": state.fees,
            "net_pnl": state.net_pnl,
            "mtm_pnl": state.mtm_pnl,
            "pending_markouts": len(self._pending_by_symbol[symbol]),
            "markouts": {
                f"{h}s": {
                    "count": stats[h].count,
                    "mean_px": stats[h].mean_px,
                    "mean_bps": stats[h].mean_bps,
                    "weighted_bps": stats[h].notional_weighted_bps,
                    "positive_rate": stats[h].positive_rate,
                }
                for h in self.horizons_s
            },
        }

    def record_fill_context(
        self,
        *,
        fill_row_id: int | None = None,
        order_id: str = "",
        symbol: str = "",
        ts_fill_ns: int = 0,
        role: str,
        sigma_bps: float,
        alpha_bps: float,
        vol_gate_active: bool,
        fast_ret_10s_bps: float,
        pos_before_usd: float,
    ) -> None:
        """Persist rich diagnostic context for a fill without changing the fills table."""
        self._conn.execute(
            """
            INSERT INTO fill_context (
                fill_row_id, symbol, order_id, ts_fill_ns, role,
                sigma_bps, alpha_bps, vol_gate_active, fast_ret_10s_bps, pos_before_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fill_row_id,
                symbol,
                order_id,
                ts_fill_ns,
                role,
                float(sigma_bps),
                float(alpha_bps),
                int(bool(vol_gate_active)),
                float(fast_ret_10s_bps),
                float(pos_before_usd),
            ),
        )
        self._mark_write()

    def flush(self) -> None:
        self._conn.commit()
        self._uncommitted_writes = 0

    def close(self) -> None:
        self.flush()
        self._conn.close()

    # ------------------------------------------------------------------
    # Internal SQLite helpers
    # ------------------------------------------------------------------

    def _ensure_symbol(self, symbol: str) -> SymbolPnLState:
        if symbol not in self._pnl:
            self._pnl[symbol] = SymbolPnLState(symbol=symbol)
            self._markout_stats[symbol] = {h: HorizonStats(horizon_s=h) for h in self.horizons_s}
            self._pending_by_symbol[symbol] = []
        return self._pnl[symbol]

    def _configure_db(self) -> None:
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                order_id TEXT NOT NULL,
                side TEXT NOT NULL,
                price REAL NOT NULL,
                qty REAL NOT NULL,
                fee REAL NOT NULL,
                mid_at_fill REAL NOT NULL,
                spread_pnl REAL NOT NULL,
                queue_ahead_start REAL NOT NULL,
                risk_mode TEXT NOT NULL,
                ts_fill_ns INTEGER NOT NULL,
                markout_1s REAL,
                markout_5s REAL,
                markout_30s REAL,
                markout_1s_bps REAL,
                markout_5s_bps REAL,
                markout_30s_bps REAL
            );
            CREATE TABLE IF NOT EXISTS fill_context (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fill_row_id INTEGER,
                symbol TEXT NOT NULL,
                order_id TEXT NOT NULL,
                ts_fill_ns INTEGER NOT NULL,
                role TEXT NOT NULL,
                sigma_bps REAL NOT NULL,
                alpha_bps REAL NOT NULL,
                vol_gate_active INTEGER NOT NULL,
                fast_ret_10s_bps REAL NOT NULL,
                pos_before_usd REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_fills_symbol_ts
                ON fills (symbol, ts_fill_ns);

            CREATE TABLE IF NOT EXISTS pnl_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts_ns INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                mid REAL NOT NULL,
                position REAL NOT NULL,
                cash REAL NOT NULL,
                spread_pnl REAL NOT NULL,
                inventory_pnl REAL NOT NULL,
                fees REAL NOT NULL,
                net_pnl REAL NOT NULL,
                fill_count INTEGER NOT NULL,
                risk_mode TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_pnl_snapshots_symbol_ts
                ON pnl_snapshots (symbol, ts_ns);
            """
        )
        self._conn.commit()

    def _persist_markout(
        self,
        fill_row_id: int,
        horizon_s: int,
        markout_px: float,
        markout_bps: float,
    ) -> None:
        col_px = f"markout_{horizon_s}s"
        col_bps = f"markout_{horizon_s}s_bps"
        self._conn.execute(
            f"UPDATE fills SET {col_px} = ?, {col_bps} = ? WHERE id = ?",
            (markout_px, markout_bps, fill_row_id),
        )
        self._mark_write()

    def _mark_write(self) -> None:
        self._uncommitted_writes += 1
        if self._uncommitted_writes >= self.commit_every:
            self.flush()