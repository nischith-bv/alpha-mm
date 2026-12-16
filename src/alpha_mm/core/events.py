from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class BookSnapshot:
    symbol: str
    ts_exchange_ms: int
    ts_local_ns: int
    last_update_id: int
    bids: list[tuple[float, float]]
    asks: list[tuple[float, float]]
    mid: float
    spread: float
    micro_price: float
    obi_l1: float
    obi_l5: float


@dataclass(frozen=True, slots=True)
class TradeEvent:
    symbol: str
    ts_exchange_ms: int
    ts_local_ns: int
    agg_trade_id: int
    price: float
    qty: float
    is_buyer_maker: bool


@dataclass(frozen=True, slots=True)
class MacroRiskState:
    risk_mode: Literal["NORMAL", "CAUTION", "DEFENSIVE"]
    spread_mult: float
    size_mult: float
    macro_prior_bps: float
    next_event_name: str
    next_event_utc: str
    reason: str
    updated_ts: float


@dataclass(frozen=True, slots=True)
class SignalState:
    symbol: str
    ts_local_ns: int
    mid: float
    alpha_hat: float
    sigma: float
    kappa: float
    toxic: bool
    obi_l5: float
    ofi: float
    trade_imbalance: float


@dataclass(frozen=True, slots=True)
class TargetQuotes:
    symbol: str
    ts_local_ns: int
    bid_px: float | None
    ask_px: float | None
    bid_qty: float
    ask_qty: float
    reservation_px: float
    reason: str


@dataclass(frozen=True, slots=True)
class FillEvent:
    symbol: str
    order_id: str
    side: Literal["BUY", "SELL"]
    price: float
    qty: float
    fee: float
    mid_at_fill: float
    queue_ahead_start: float
    risk_mode: str
    ts_fill_ns: int