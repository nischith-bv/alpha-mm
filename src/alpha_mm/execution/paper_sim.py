from __future__ import annotations

import heapq
import logging
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from alpha_mm.core.events import BookSnapshot, FillEvent, TargetQuotes, TradeEvent
from alpha_mm.core.quote_edge import edge_price_bounds, meets_side_edge

logger = logging.getLogger(__name__)

Side = Literal["BUY", "SELL"]
NS_PER_MS = 1_000_000


@dataclass(frozen=True)
class PaperSimConfig:
    """Configuration for the latency + FIFO queue-aware paper matching engine."""

    maker_fee: float = 0.00020          # 0.020% Binance USD-M Futures regular tier
    taker_fee: float = 0.00050          # 0.050% (unused while post_only=True)
    latency_ms: float = 100.0           # Backward-compatible fixed latency fallback
    min_latency_ms: float | None = None
    max_latency_ms: float | None = None
    random_seed: int = 7
    post_only: bool = True              # Reject orders that would cross the live book
    queue_position_factor: float = 1.0  # 1.0 = pessimistic back of visible queue
    cancel_shrink_queue: bool = False   # Cancellations are not assumed to be executions
    price_eps: float = 1e-9
    qty_eps: float = 1e-12
    max_position_notional_usd: float | None = None
    min_edge_bps: float | None = None
    edge_entry_only: bool = False
    dust_notional_usd: float = 0.0
    apply_actions_in_wire_order: bool = True   # Execute matured cancels/replaces in FIFO arrival order
    strict_print_through_fill: bool = True     # Fill within cap when same-side trade prints strictly through price
    min_edge_bps_by_symbol: dict[str, float] = field(default_factory=dict)
    max_position_notional_usd_by_symbol: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PaperSimConfig:
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = sorted(set(data) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown PaperSimConfig keys: {', '.join(unknown)}")
        return cls(**data)


@dataclass
class PaperOrder:
    """Active resting limit order on the simulated exchange."""

    order_id: str
    symbol: str
    side: Side
    price: float
    orig_qty: float
    remaining_qty: float
    queue_ahead: float
    queue_ahead_start: float
    risk_mode: str
    ts_active_ns: int


@dataclass
class SymbolAccountState:
    """Per-symbol simulated cash, inventory, and execution diagnostics."""

    symbol: str
    position: float = 0.0
    cash: float = 0.0           # Net cash including paid fees
    fees_paid: float = 0.0
    fill_count: int = 0
    post_only_rejects: int = 0
    edge_rejects: int = 0
    orders_placed: int = 0
    orders_cancelled: int = 0

    def mark_to_market_pnl(self, mid: float) -> float:
        return self.cash + self.position * mid


@dataclass(order=True)
class _PendingAction:
    """In-flight wire action (cancel or replace) ordered by arrival timestamp."""

    effective_ns: int
    seq: int
    symbol: str = field(compare=False)
    side: Side = field(compare=False)
    target_px: float | None = field(compare=False)
    target_qty: float = field(compare=False)
    risk_mode: str = field(compare=False)


class PaperExecutionEngine:
    """Latency + FIFO queue-aware paper matching engine for two-sided market making.

    All matching decisions are driven strictly by event timestamps (`ts_local_ns`),
    enabling deterministic offline Parquet replay and live asyncio execution.
    """

    def __init__(
        self,
        config: PaperSimConfig | None = None,
        on_fill: Callable[[FillEvent], None] | None = None,
    ) -> None:
        self.config = config or PaperSimConfig()
        self._on_fill_cb = on_fill

        cap = self.config.max_position_notional_usd
        if cap is not None and (not math.isfinite(cap) or cap <= 0):
            raise ValueError("max_position_notional_usd must be finite and positive")
        if self.config.min_edge_bps is not None:
            edge_price_bounds(1.0, self.config.maker_fee, self.config.min_edge_bps)
        for sym, me in self.config.min_edge_bps_by_symbol.items():
            edge_price_bounds(1.0, self.config.maker_fee, me)
        for sym, mcap in self.config.max_position_notional_usd_by_symbol.items():
            if not math.isfinite(mcap) or mcap <= 0:
                raise ValueError(f"max_position_notional_usd_by_symbol[{sym}] must be finite and positive")

        lo = self.config.min_latency_ms
        hi = self.config.max_latency_ms
        if lo is not None and lo < 0 or hi is not None and hi < 0:
            raise ValueError("latency bounds must be non-negative")
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("min_latency_ms cannot exceed max_latency_ms")
        self._rng = random.Random(self.config.random_seed)
        self._order_seq = 0
        self._action_seq = 0

        self._latest_books: dict[str, BookSnapshot] = {}
        self._active_orders: dict[str, dict[Side, PaperOrder | None]] = {}
        self._accounts: dict[str, SymbolAccountState] = {}

        # Min-heap of in-flight wire commands and latest desired state per (symbol, side)
        self._pending_heap: list[_PendingAction] = []
        self._latest_pending: dict[tuple[str, Side], _PendingAction] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit_quotes(self, quotes: TargetQuotes, risk_mode: str = "NORMAL") -> None:
        """Schedule cancel/replace actions for bid and ask with wire latency."""
        symbol = quotes.symbol
        self._ensure_symbol(symbol)

        self._schedule_side(
            symbol=symbol,
            side="BUY",
            target_px=quotes.bid_px,
            target_qty=quotes.bid_qty,
            ts_local_ns=quotes.ts_local_ns,
            risk_mode=risk_mode,
        )
        self._schedule_side(
            symbol=symbol,
            side="SELL",
            target_px=quotes.ask_px,
            target_qty=quotes.ask_qty,
            ts_local_ns=quotes.ts_local_ns,
            risk_mode=risk_mode,
        )

        # Immediately activate if latency_ms == 0
        if self.config.latency_ms <= 0 and (self.config.min_latency_ms or 0) <= 0 and (self.config.max_latency_ms or 0) <= 0:
            self._process_pending_actions(quotes.ts_local_ns)

    def cancel_all(self, symbol: str, ts_local_ns: int, risk_mode: str = "NORMAL") -> None:
        """Schedule wire-delayed cancels for both sides on a symbol."""
        self._ensure_symbol(symbol)
        self._schedule_side(symbol, "BUY", None, 0.0, ts_local_ns, risk_mode)
        self._schedule_side(symbol, "SELL", None, 0.0, ts_local_ns, risk_mode)
        if self.config.latency_ms <= 0 and (self.config.min_latency_ms or 0) <= 0 and (self.config.max_latency_ms or 0) <= 0:
            self._process_pending_actions(ts_local_ns)
    def emergency_cancel(self, symbol: str) -> None:
        """Immediately invalidate pending actions and remove active paper orders."""
        self._ensure_symbol(symbol)

        self._pending_heap = [
            action for action in self._pending_heap
            if action.symbol != symbol
        ]
        heapq.heapify(self._pending_heap)

        for key in list(self._latest_pending):
            if key[0] == symbol:
                del self._latest_pending[key]

        orders = self._active_orders[symbol]
        account = self._accounts[symbol]

        for side in ("BUY", "SELL"):
            if orders[side] is not None:
                orders[side] = None
                account.orders_cancelled += 1
    def on_book(self, snapshot: BookSnapshot) -> None:
        """Update local book reference, activate matured orders, and clamp queue depth.

        Does NOT produce naive touch-fills; fills occur exclusively on real trades.
        """
        symbol = snapshot.symbol
        self._ensure_symbol(symbol)

        # Activate any wire actions that arrived strictly before this snapshot
        self._process_pending_actions(snapshot.ts_local_ns - 1)

        self._latest_books[symbol] = snapshot

        # Activate actions maturing exactly at this snapshot timestamp against fresh book
        self._process_pending_actions(snapshot.ts_local_ns)

        if self.config.cancel_shrink_queue:
            self._clamp_queue_from_book(snapshot)

    def on_trade(self, trade: TradeEvent) -> list[FillEvent]:
        """Process a real exchange aggTrade against active resting orders."""
        symbol = trade.symbol
        self._ensure_symbol(symbol)

        # Activate wire actions that reached the matching engine at or before trade time
        self._process_pending_actions(trade.ts_local_ns)

        if trade.qty <= self.config.qty_eps:
            return []

        fills: list[FillEvent] = []
        orders = self._active_orders[symbol]

        # Check resting BUY order:
        #   - At-price: ONLY aggressive SELLS (is_buyer_maker=True) deplete bid queue.
        #   - Strict print-through (trade.price < bid_px): market swept below our bid.
        buy_order = orders["BUY"]
        if buy_order is not None:
            fill = self._match_buy_order(buy_order, trade)
            if fill is not None:
                fills.append(fill)

        # Check resting SELL order:
        #   - At-price: ONLY aggressive BUYS (is_buyer_maker=False) deplete ask queue.
        #   - Strict print-through (trade.price > ask_px): market swept above our ask.
        sell_order = orders["SELL"]
        if sell_order is not None:
            fill = self._match_sell_order(sell_order, trade)
            if fill is not None:
                fills.append(fill)

        return fills

    def advance_time(self, ts_local_ns: int) -> None:
        """Flush matured wire actions up to ts_local_ns (useful in tests/replay)."""
        self._process_pending_actions(ts_local_ns)

    def get_position(self, symbol: str) -> float:
        return self._ensure_symbol(symbol).position

    def get_account_state(self, symbol: str) -> SymbolAccountState:
        return self._ensure_symbol(symbol)

    def get_active_orders(self, symbol: str) -> dict[Side, PaperOrder | None]:
        self._ensure_symbol(symbol)
        return dict(self._active_orders[symbol])

    def pending_action_count(self) -> int:
        return len(self._pending_heap)

    # ------------------------------------------------------------------
    # Internal scheduling & activation
    # ------------------------------------------------------------------

    def _ensure_symbol(self, symbol: str) -> SymbolAccountState:
        if symbol not in self._accounts:
            self._accounts[symbol] = SymbolAccountState(symbol=symbol)
            self._active_orders[symbol] = {"BUY": None, "SELL": None}
        return self._accounts[symbol]

    def _schedule_side(
        self,
        symbol: str,
        side: Side,
        target_px: float | None,
        target_qty: float,
        ts_local_ns: int,
        risk_mode: str,
    ) -> None:
        # Normalize non-positive quantity to cancel
        norm_px: float | None = target_px if (target_px is not None and target_qty > self.config.qty_eps) else None
        norm_qty: float = target_qty if norm_px is not None else 0.0

        # Compare against latest in-flight target (if any), else currently resting order
        key = (symbol, side)
        pending = self._latest_pending.get(key)
        if pending is not None:
            ref_px = pending.target_px
            ref_qty = pending.target_qty
        else:
            active = self._active_orders[symbol][side]
            ref_px = active.price if active is not None else None
            ref_qty = active.orig_qty if active is not None else 0.0

        if self._same_quote(ref_px, ref_qty, norm_px, norm_qty):
            return

        self._action_seq += 1
        latency_ms = self.config.latency_ms
        if self.config.min_latency_ms is not None or self.config.max_latency_ms is not None:
            lo = self.config.min_latency_ms if self.config.min_latency_ms is not None else latency_ms
            hi = self.config.max_latency_ms if self.config.max_latency_ms is not None else latency_ms
            latency_ms = self._rng.uniform(lo, hi)
        latency_ns = int(round(latency_ms * NS_PER_MS))
        action = _PendingAction(
            effective_ns=ts_local_ns + latency_ns,
            seq=self._action_seq,
            symbol=symbol,
            side=side,
            target_px=norm_px,
            target_qty=norm_qty,
            risk_mode=risk_mode,
        )
        heapq.heappush(self._pending_heap, action)
        self._latest_pending[key] = action

    def _same_quote(
        self,
        px_a: float | None,
        qty_a: float,
        px_b: float | None,
        qty_b: float,
    ) -> bool:
        if px_a is None and px_b is None:
            return True
        if px_a is None or px_b is None:
            return False
        return (
            abs(px_a - px_b) <= self.config.price_eps
            and abs(qty_a - qty_b) <= self.config.qty_eps
        )

    def _process_pending_actions(self, up_to_ns: int) -> None:
        while self._pending_heap and self._pending_heap[0].effective_ns <= up_to_ns:
            action = heapq.heappop(self._pending_heap)
            key = (action.symbol, action.side)
            is_latest = self._latest_pending.get(key) is action
            if is_latest:
                del self._latest_pending[key]
            elif not self.config.apply_actions_in_wire_order:
                continue
            self._activate_action(action)

    def _activate_action(self, action: _PendingAction) -> None:
        account = self._ensure_symbol(action.symbol)
        orders = self._active_orders[action.symbol]
        existing = orders[action.side]

        # Cancel existing resting order on this side first
        if existing is not None:
            orders[action.side] = None
            account.orders_cancelled += 1

        if action.target_px is None or action.target_qty <= self.config.qty_eps:
            return

        book = self._latest_books.get(action.symbol)

        sym_min_edge = self.config.min_edge_bps_by_symbol.get(action.symbol.upper(), self.config.min_edge_bps)
        if sym_min_edge is not None:
            mid_ok = book is not None and math.isfinite(book.mid) and book.mid > 0
            pos_usd = abs(account.position) * book.mid if mid_ok else 0.0
            is_material = pos_usd >= self.config.dust_notional_usd if self.config.dust_notional_usd > 0 else True
            is_reducing = is_material and (
                (action.side == "BUY" and account.position < -self.config.qty_eps)
                or (action.side == "SELL" and account.position > self.config.qty_eps)
            )
            if not (self.config.edge_entry_only and is_reducing):
                if not mid_ok:
                    account.edge_rejects += 1
                    return
                max_bid, min_ask = edge_price_bounds(
                    book.mid, self.config.maker_fee, sym_min_edge
                )
                bound = max_bid if action.side == "BUY" else min_ask
                if not meets_side_edge(action.target_px, bound, buy=action.side == "BUY", mid=book.mid):
                    account.edge_rejects += 1
                    return

        # Inventory may have changed while this replacement was in flight.
        qty = min(action.target_qty, self._position_room(action.symbol, action.side))
        if qty <= self.config.qty_eps:
            return

        # Post-only check against live top-of-book at activation time
        if self.config.post_only and book is not None:
            if action.side == "BUY" and book.asks:
                best_ask = book.asks[0][0]
                if action.target_px >= best_ask - self.config.price_eps:
                    account.post_only_rejects += 1
                    logger.debug(
                        "Post-only reject BUY %s @ %s (best_ask=%s)",
                        action.symbol,
                        action.target_px,
                        best_ask,
                    )
                    return
            elif action.side == "SELL" and book.bids:
                best_bid = book.bids[0][0]
                if action.target_px <= best_bid + self.config.price_eps:
                    account.post_only_rejects += 1
                    logger.debug(
                        "Post-only reject SELL %s @ %s (best_bid=%s)",
                        action.symbol,
                        action.target_px,
                        best_bid,
                    )
                    return

        queue_ahead = self._estimate_initial_queue(action.side, action.target_px, book)

        self._order_seq += 1
        order = PaperOrder(
            order_id=f"paper-{action.symbol}-{self._order_seq}",
            symbol=action.symbol,
            side=action.side,
            price=action.target_px,
            orig_qty=qty,
            remaining_qty=qty,
            queue_ahead=queue_ahead,
            queue_ahead_start=queue_ahead,
            risk_mode=action.risk_mode,
            ts_active_ns=action.effective_ns,
        )
        orders[action.side] = order
        account.orders_placed += 1

    def _position_room(self, symbol: str, side: Side) -> float:
        """Maximum additional quantity at the latest book mid.

        With a cap enabled, missing or invalid marks prevent new exposure.
        Existing inventory can exceed the cap after a market move.
        """
        cap = self.config.max_position_notional_usd_by_symbol.get(symbol.upper(), self.config.max_position_notional_usd)
        if cap is None:
            return math.inf
        book = self._latest_books.get(symbol)
        if book is None or not math.isfinite(book.mid) or book.mid <= 0:
            return 0.0
        limit = cap / book.mid
        position = self._accounts[symbol].position
        return max(0.0, limit - position if side == "BUY" else limit + position)

    def _estimate_initial_queue(
        self,
        side: Side,
        price: float,
        book: BookSnapshot | None,
    ) -> float:
        if book is None:
            return 0.0

        levels = book.bids if side == "BUY" else book.asks
        if not levels:
            return 0.0

        for lvl_px, lvl_qty in levels:
            if abs(lvl_px - price) <= self.config.price_eps:
                return max(0.0, lvl_qty * self.config.queue_position_factor)

        # If quoting deeper than the captured top-N snapshot, conservatively assume
        # at least the deepest visible level's size is ahead of us.
        deepest_px, deepest_qty = levels[-1]
        if side == "BUY" and price < deepest_px - self.config.price_eps:
            return max(0.0, deepest_qty * self.config.queue_position_factor)
        if side == "SELL" and price > deepest_px + self.config.price_eps:
            return max(0.0, deepest_qty * self.config.queue_position_factor)

        # New price level inside the spread or between existing levels -> front of queue
        return 0.0

    def _clamp_queue_from_book(self, snapshot: BookSnapshot) -> None:
        orders = self._active_orders[snapshot.symbol]

        buy = orders["BUY"]
        if buy is not None and snapshot.bids:
            for lvl_px, lvl_qty in snapshot.bids:
                if abs(lvl_px - buy.price) <= self.config.price_eps:
                    buy.queue_ahead = min(buy.queue_ahead, max(0.0, lvl_qty))
                    break

        sell = orders["SELL"]
        if sell is not None and snapshot.asks:
            for lvl_px, lvl_qty in snapshot.asks:
                if abs(lvl_px - sell.price) <= self.config.price_eps:
                    sell.queue_ahead = min(sell.queue_ahead, max(0.0, lvl_qty))
                    break

    # ------------------------------------------------------------------
    # FIFO matching & accounting
    # ------------------------------------------------------------------

    def _match_buy_order(self, order: PaperOrder, trade: TradeEvent) -> FillEvent | None:
        eps = self.config.price_eps

        if self.config.strict_print_through_fill and trade.is_buyer_maker and trade.price < order.price - eps:
            order.queue_ahead = 0.0
            return self._record_fill(order, order.remaining_qty, trade)

        # At-price (or through-price when strict_print_through_fill=False): queue-depleted fill.
        if trade.is_buyer_maker and trade.price <= order.price + eps:
            return self._deplete_and_fill(order, trade)

        return None

    def _match_sell_order(self, order: PaperOrder, trade: TradeEvent) -> FillEvent | None:
        eps = self.config.price_eps

        if self.config.strict_print_through_fill and not trade.is_buyer_maker and trade.price > order.price + eps:
            order.queue_ahead = 0.0
            return self._record_fill(order, order.remaining_qty, trade)

        if not trade.is_buyer_maker and trade.price >= order.price - eps:
            return self._deplete_and_fill(order, trade)

        return None

    def _deplete_and_fill(self, order: PaperOrder, trade: TradeEvent) -> FillEvent | None:
        if trade.qty <= order.queue_ahead + self.config.qty_eps:
            order.queue_ahead = max(0.0, order.queue_ahead - trade.qty)
            return None

        excess = trade.qty - order.queue_ahead
        order.queue_ahead = 0.0
        fill_qty = min(order.remaining_qty, excess)
        if fill_qty <= self.config.qty_eps:
            return None

        return self._record_fill(order, fill_qty, trade)

    def _record_fill(
        self,
        order: PaperOrder,
        fill_qty: float,
        trade: TradeEvent,
    ) -> FillEvent | None:
        account = self._accounts[order.symbol]
        # Recheck at match time as the mark and position can change after activation.
        fill_qty = min(fill_qty, self._position_room(order.symbol, order.side))
        if fill_qty <= self.config.qty_eps:
            self._active_orders[order.symbol][order.side] = None
            account.orders_cancelled += 1
            return None
        notional = order.price * fill_qty
        fee = notional * self.config.maker_fee

        if order.side == "BUY":
            account.position += fill_qty
            account.cash -= notional + fee
        else:
            account.position -= fill_qty
            account.cash += notional - fee

        account.fees_paid += fee
        account.fill_count += 1

        order.remaining_qty = max(0.0, order.remaining_qty - fill_qty)
        if order.remaining_qty <= self.config.qty_eps:
            self._active_orders[order.symbol][order.side] = None
        elif self._position_room(order.symbol, order.side) <= self.config.qty_eps:
            # Do not leave a remainder resting after reaching the cap.
            self._active_orders[order.symbol][order.side] = None
            account.orders_cancelled += 1

        book = self._latest_books.get(order.symbol)
        mid_at_fill = book.mid if (book is not None and book.mid > 0.0) else trade.price

        fill = FillEvent(
            symbol=order.symbol,
            order_id=order.order_id,
            side=order.side,
            price=order.price,
            qty=fill_qty,
            fee=fee,
            mid_at_fill=mid_at_fill,
            queue_ahead_start=order.queue_ahead_start,
            risk_mode=order.risk_mode,
            ts_fill_ns=trade.ts_local_ns,
        )

        if self._on_fill_cb is not None:
            self._on_fill_cb(fill)

        return fill

class AsyncPaperExecutionEngine:
    """Async ExecutionEngine adapter over PaperExecutionEngine for live asyncio loops.

    Keeps PaperExecutionEngine synchronous for fast offline Parquet replay while
    conforming strictly to the async ExecutionEngine protocol.
    """

    def __init__(
        self,
        config: PaperSimConfig | None = None,
        on_fill: Callable[[FillEvent], None] | None = None,
        engine: PaperExecutionEngine | None = None,
    ) -> None:
        self._engine = (
            engine
            if engine is not None
            else PaperExecutionEngine(config=config, on_fill=on_fill)
        )
        self._last_book_key: dict[str, tuple[int, int]] = {}

    @property
    def engine(self) -> PaperExecutionEngine:
        return self._engine

    async def on_book(self, book: BookSnapshot) -> None:
        self._ingest_book_if_newer(book)

    async def submit_quotes(
        self,
        quotes: TargetQuotes,
        book: BookSnapshot,
        risk_mode: str = "NORMAL",
    ) -> list[FillEvent]:
        self._ingest_book_if_newer(book)
        self._engine.submit_quotes(quotes, risk_mode=risk_mode)
        return []

    async def on_trade(
        self,
        trade: TradeEvent,
        book: BookSnapshot | None = None,
    ) -> list[FillEvent]:
        if book is not None:
            self._ingest_book_if_newer(book)
        return self._engine.on_trade(trade)

    async def cancel_all(
        self,
        symbol: str,
        ts_local_ns: int,
        risk_mode: str = "NORMAL",
    ) -> None:
        self._engine.cancel_all(symbol, ts_local_ns=ts_local_ns, risk_mode=risk_mode)
    def emergency_cancel(self, symbol: str) -> None:
        """Immediate local safety cancellation; bypasses simulated wire latency."""
        self._engine.emergency_cancel(symbol)
    def get_position(self, symbol: str) -> float:
        return self._engine.get_position(symbol)

    def get_account_state(self, symbol: str) -> SymbolAccountState:
        return self._engine.get_account_state(symbol)

    def get_active_orders(self, symbol: str) -> dict[Side, PaperOrder | None]:
        return self._engine.get_active_orders(symbol)

    def _ingest_book_if_newer(self, book: BookSnapshot) -> None:
        key = (book.ts_local_ns, book.last_update_id)
        prev = self._last_book_key.get(book.symbol)
        if prev is None or key > prev:
            self._last_book_key[book.symbol] = key
            self._engine.on_book(book)
