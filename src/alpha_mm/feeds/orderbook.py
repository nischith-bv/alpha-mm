from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum, auto
import time

import numpy as np

from alpha_mm.core.events import BookSnapshot


class SequenceGapError(Exception):
    """Raised when Binance depthUpdate continuity fails or snapshot is stale."""


class _SyncState(Enum):
    UNSYNCED = auto()
    SNAPSHOT_LOADED = auto()
    SYNCED = auto()


@dataclass(frozen=True, slots=True)
class _RawDepthUpdate:
    event_time_ms: int
    first_update_id: int
    final_update_id: int
    prev_final_update_id: int
    bids: list[list[str]]
    asks: list[list[str]]


class LocalOrderBook:
    """Sequence-verified Binance USD-M Futures L2 orderbook per symbol."""

    def __init__(self, symbol: str, top_n: int = 20, max_buffer: int = 4000) -> None:
        self.symbol = symbol.upper()
        self.top_n = top_n
        self._bids: dict[Decimal, Decimal] = {}
        self._asks: dict[Decimal, Decimal] = {}
        self._buffer: deque[_RawDepthUpdate] = deque(maxlen=max_buffer)
        self._state: _SyncState = _SyncState.UNSYNCED
        self._snapshot_id: int = 0
        self._last_update_id: int = 0
        self._prev_u: int | None = None
        self.gap_count: int = 0
        self.resync_count: int = 0

    @property
    def synced(self) -> bool:
        return self._state is _SyncState.SYNCED

    @property
    def last_update_id(self) -> int:
        return self._last_update_id

    def reset(self) -> None:
        self._bids.clear()
        self._asks.clear()
        self._buffer.clear()
        self._state = _SyncState.UNSYNCED
        self._snapshot_id = 0
        self._last_update_id = 0
        self._prev_u = None

    def force_sequence_mismatch(self) -> None:
        """Test helper: corrupt prev_u so the next live diff triggers auto-resync."""
        if self._state is _SyncState.SYNCED:
            self._prev_u = -1

    @staticmethod
    def _parse_update(payload: dict) -> _RawDepthUpdate:
        return _RawDepthUpdate(
            event_time_ms=int(payload["E"]),
            first_update_id=int(payload["U"]),
            final_update_id=int(payload["u"]),
            prev_final_update_id=int(payload["pu"]),
            bids=payload.get("b", []),
            asks=payload.get("a", []),
        )

    def buffer_update(self, payload: dict) -> None:
        self._buffer.append(self._parse_update(payload))

    def apply_snapshot(self, snapshot_payload: dict) -> list[BookSnapshot]:
        """Load REST /fapi/v1/depth snapshot and reconcile any buffered WS diffs."""
        self._bids.clear()
        self._asks.clear()

        snap_id = int(snapshot_payload["lastUpdateId"])
        self._snapshot_id = snap_id
        self._last_update_id = snap_id
        self._prev_u = None
        self._state = _SyncState.SNAPSHOT_LOADED

        for px_str, qty_str in snapshot_payload.get("bids", []):
            qty = Decimal(qty_str)
            if qty > 0:
                self._bids[Decimal(px_str)] = qty

        for px_str, qty_str in snapshot_payload.get("asks", []):
            qty = Decimal(qty_str)
            if qty > 0:
                self._asks[Decimal(px_str)] = qty

        emitted: list[BookSnapshot] = []
        while self._buffer:
            upd = self._buffer.popleft()
            snap = self._process_update(upd)
            if snap is not None:
                emitted.append(snap)

        return emitted

    def apply_live_update(self, payload: dict) -> BookSnapshot | None:
        """Handle a live WS depthUpdate event without blocking the socket loop."""
        upd = self._parse_update(payload)
        if self._state is _SyncState.UNSYNCED:
            self._buffer.append(upd)
            return None
        return self._process_update(upd)

    def _process_update(self, upd: _RawDepthUpdate) -> BookSnapshot | None:
        if self._state is _SyncState.SNAPSHOT_LOADED:
            if upd.final_update_id < self._snapshot_id:
                return None

            is_overlap_bridge = upd.first_update_id <= self._snapshot_id <= upd.final_update_id
            is_boundary_bridge = upd.prev_final_update_id == self._snapshot_id
            if is_overlap_bridge or is_boundary_bridge:
                self._apply_levels(upd.bids, upd.asks)
                self._last_update_id = upd.final_update_id
                self._prev_u = upd.final_update_id
                self._state = _SyncState.SYNCED
                return self.snapshot(upd.event_time_ms)

            snap_id = self._snapshot_id
            self.reset()
            self._buffer.append(upd)
            raise SequenceGapError(
                f"{self.symbol} stale snapshot: lastUpdateId={snap_id}, first diff U={upd.first_update_id} pu={upd.prev_final_update_id}"
            )

        if upd.final_update_id <= self._last_update_id:
            return None

        if self._prev_u is not None and upd.prev_final_update_id != self._prev_u:
            prev_expected = self._prev_u
            self.gap_count += 1
            self.reset()
            self._buffer.append(upd)
            raise SequenceGapError(
                f"{self.symbol} sequence gap: pu={upd.prev_final_update_id} != prev_u={prev_expected}"
            )

        self._apply_levels(upd.bids, upd.asks)
        self._last_update_id = upd.final_update_id
        self._prev_u = upd.final_update_id
        return self.snapshot(upd.event_time_ms)

    def _apply_levels(self, bids: list[list[str]], asks: list[list[str]]) -> None:
        for px_str, qty_str in bids:
            px = Decimal(px_str)
            qty = Decimal(qty_str)
            if qty <= 0:
                self._bids.pop(px, None)
            else:
                self._bids[px] = qty

        for px_str, qty_str in asks:
            px = Decimal(px_str)
            qty = Decimal(qty_str)
            if qty <= 0:
                self._asks.pop(px, None)
            else:
                self._asks[px] = qty

    def snapshot(self, ts_exchange_ms: int = 0) -> BookSnapshot | None:
        if not self._bids or not self._asks:
            return None

        sorted_bids = sorted(self._bids.items(), key=lambda kv: kv[0], reverse=True)[: self.top_n]
        sorted_asks = sorted(self._asks.items(), key=lambda kv: kv[0], reverse=False)[: self.top_n]

        bids_f = [(float(px), float(qty)) for px, qty in sorted_bids]
        asks_f = [(float(px), float(qty)) for px, qty in sorted_asks]

        best_bid_px, best_bid_qty = bids_f[0]
        best_ask_px, best_ask_qty = asks_f[0]
        mid = 0.5 * (best_bid_px + best_ask_px)
        spread = best_ask_px - best_bid_px

        denom_l1 = best_bid_qty + best_ask_qty
        obi_l1 = (best_bid_qty - best_ask_qty) / denom_l1 if denom_l1 > 0 else 0.0
        micro_price = (
            (best_ask_px * best_bid_qty + best_bid_px * best_ask_qty) / denom_l1
            if denom_l1 > 0
            else mid
        )

        b5 = np.fromiter((q for _, q in bids_f[:5]), dtype=np.float64)
        a5 = np.fromiter((q for _, q in asks_f[:5]), dtype=np.float64)
        sum_b5 = float(b5.sum())
        sum_a5 = float(a5.sum())
        denom_l5 = sum_b5 + sum_a5
        obi_l5 = (sum_b5 - sum_a5) / denom_l5 if denom_l5 > 0 else 0.0

        return BookSnapshot(
            symbol=self.symbol,
            ts_exchange_ms=ts_exchange_ms,
            ts_local_ns=time.time_ns(),
            last_update_id=self._last_update_id,
            bids=bids_f,
            asks=asks_f,
            mid=mid,
            spread=spread,
            micro_price=micro_price,
            obi_l1=obi_l1,
            obi_l5=obi_l5,
        )