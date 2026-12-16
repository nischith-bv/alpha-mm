from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR

from alpha_mm.core.events import BookSnapshot, MacroRiskState, SignalState, TargetQuotes


@dataclass(frozen=True)
class SymbolSpec:
    tick_size: float
    step_size: float
    min_qty: float


@dataclass(frozen=True)
class QuoterConfig:
    maker_fee: float = 0.00020
    min_edge_bps: float = 0.5
    gamma: float = 0.25
    tau_sec: float = 30.0
    toxicity_spread_mult: float = 1.5
    toxicity_size_mult: float = 0.5
    max_notional_usd: float = 1_500.0
    base_order_notional_usd: float = 250.0
    max_drawdown_usd: float = 150.0
    min_requote_ticks: int = 1
    max_quote_age_ms: int = 1_000
    symbols: dict[str, SymbolSpec] = field(
        default_factory=lambda: {
            "SOLUSDT": SymbolSpec(tick_size=0.01, step_size=0.01, min_qty=0.01),
            "SUIUSDT": SymbolSpec(tick_size=0.0001, step_size=0.1, min_qty=0.1),
        }
    )


def round_down_tick(price: float, tick_size: float) -> float:
    d_px = Decimal(str(price))
    d_tick = Decimal(str(tick_size))
    ticks = (d_px / d_tick).to_integral_value(rounding=ROUND_FLOOR)
    return float(ticks * d_tick)


def round_up_tick(price: float, tick_size: float) -> float:
    d_px = Decimal(str(price))
    d_tick = Decimal(str(tick_size))
    ticks = (d_px / d_tick).to_integral_value(rounding=ROUND_CEILING)
    return float(ticks * d_tick)


def round_qty_step(qty: float, step_size: float, min_qty: float) -> float:
    if qty <= 0.0:
        return 0.0
    d_qty = Decimal(str(qty))
    d_step = Decimal(str(step_size))
    steps = (d_qty / d_step).to_integral_value(rounding=ROUND_DOWN)
    rounded = float(steps * d_step)
    return rounded if rounded >= min_qty else 0.0


class AvellanedaStoikovQuoter:
    """
    Alpha-skewed Avellaneda-Stoikov + Cartea-Jaimungal market-making quoter.

    - compute_quotes(...) is pure (modulo drawdown high-water mark) for diagnostics/tests.
    - on_tick(...) applies requote throttling while always bypassing throttle on risk pulls
      or stale quotes that would cross the updated BBO.
    """

    def __init__(self, config: QuoterConfig | None = None) -> None:
        self.cfg = config or QuoterConfig()
        self._peak_pnl: float = 0.0
        self._kill_switch_tripped: bool = False
        self._last_quotes: dict[str, TargetQuotes] = {}

    @property
    def kill_switch_tripped(self) -> bool:
        return self._kill_switch_tripped

    def reset_kill_switch(self, current_pnl: float = 0.0) -> None:
        self._kill_switch_tripped = False
        self._peak_pnl = current_pnl

    def _get_spec(self, symbol: str) -> SymbolSpec:
        spec = self.cfg.symbols.get(symbol)
        if spec is None:
            raise KeyError(f"No SymbolSpec configured for {symbol}")
        return spec

    def compute_quotes(
        self,
        book: BookSnapshot,
        signal: SignalState,
        macro: MacroRiskState,
        position: float,
        total_pnl: float = 0.0,
    ) -> TargetQuotes:
        """Compute unthrottled TargetQuotes according to Section 4 mathematics."""
        spec = self._get_spec(book.symbol)
        s_t = book.mid
        best_bid = book.bids[0][0] if book.bids else 0.0
        best_ask = book.asks[0][0] if book.asks else 0.0

        # 1. Reservation Price (r_t)
        alpha_macro = s_t * macro.macro_prior_bps * 1e-4
        gamma = max(self.cfg.gamma, 1e-9)
        sigma_sq_tau = (signal.sigma ** 2) * self.cfg.tau_sec
        r_t = (s_t + signal.alpha_hat + alpha_macro) - position * gamma * sigma_sq_tau

        # 2. Drawdown kill-switch check
        if total_pnl > self._peak_pnl:
            self._peak_pnl = total_pnl
        if (self._peak_pnl - total_pnl) >= self.cfg.max_drawdown_usd:
            self._kill_switch_tripped = True

        if self._kill_switch_tripped:
            return TargetQuotes(
                symbol=book.symbol,
                ts_local_ns=book.ts_local_ns,
                bid_px=None,
                ask_px=None,
                bid_qty=0.0,
                ask_qty=0.0,
                reservation_px=r_t,
                reason="KILL_SWITCH_DRAWDOWN",
            )

        if best_bid <= 0.0 or best_ask <= 0.0 or best_bid >= best_ask:
            return TargetQuotes(
                symbol=book.symbol,
                ts_local_ns=book.ts_local_ns,
                bid_px=None,
                ask_px=None,
                bid_qty=0.0,
                ask_qty=0.0,
                reservation_px=r_t,
                reason="INVALID_BOOK",
            )

        # 3. Macro full-blackout check (size_mult == 0 pulls both sides)
        if macro.size_mult <= 0.0:
            return TargetQuotes(
                symbol=book.symbol,
                ts_local_ns=book.ts_local_ns,
                bid_px=None,
                ask_px=None,
                bid_qty=0.0,
                ask_qty=0.0,
                reservation_px=r_t,
                reason=f"MACRO_PULL:{macro.risk_mode}",
            )

        # 4. Optimal A-S Spread + Hard Fee Floor
        kappa_t = max(signal.kappa, 1e-9)
        delta_as = gamma * sigma_sq_tau + (2.0 / gamma) * math.log(1.0 + gamma / kappa_t)

        eff_spread_mult = macro.spread_mult * (
            self.cfg.toxicity_spread_mult if signal.toxic else 1.0
        )
        min_edge = s_t * self.cfg.min_edge_bps * 1e-4
        fee_floor = 2.0 * self.cfg.maker_fee * s_t + min_edge
        delta_total = max(eff_spread_mult * delta_as, fee_floor)

        # 5. Tick rounding
        bid_px: float | None = round_down_tick(r_t - 0.5 * delta_total, spec.tick_size)
        ask_px: float | None = round_up_tick(r_t + 0.5 * delta_total, spec.tick_size)

        # 6. Post-only guard: never cross opposite best quote
        max_passive_bid = round_down_tick(best_ask - spec.tick_size, spec.tick_size)
        min_passive_ask = round_up_tick(best_bid + spec.tick_size, spec.tick_size)
        bid_px = min(bid_px, max_passive_bid)
        ask_px = max(ask_px, min_passive_ask)

        # Prevent self-cross after clamping
        if bid_px >= ask_px:
            bid_px = min(bid_px, round_down_tick(best_bid, spec.tick_size))
            ask_px = max(ask_px, round_up_tick(best_ask, spec.tick_size))
            if bid_px >= ask_px:
                return TargetQuotes(
                    symbol=book.symbol,
                    ts_local_ns=book.ts_local_ns,
                    bid_px=None,
                    ask_px=None,
                    bid_qty=0.0,
                    ask_qty=0.0,
                    reservation_px=r_t,
                    reason="SELF_CROSS_GUARD",
                )

        # 7. Sizing, macro/toxicity scaling, and hard inventory caps
        eff_size_mult = macro.size_mult * (
            self.cfg.toxicity_size_mult if signal.toxic else 1.0
        )
        base_qty = (self.cfg.base_order_notional_usd * eff_size_mult) / s_t
        max_inv_base = self.cfg.max_notional_usd / s_t

        reasons: list[str] = [macro.risk_mode]
        if signal.toxic:
            reasons.append("TOXIC")

        # Remaining capacity on each side
        buy_room = max(0.0, max_inv_base - position)
        sell_room = max(0.0, max_inv_base + position)

        bid_qty = round_qty_step(min(base_qty, buy_room), spec.step_size, spec.min_qty)
        ask_qty = round_qty_step(min(base_qty, sell_room), spec.step_size, spec.min_qty)

        if bid_qty <= 0.0:
            bid_px = None
            reasons.append("MAX_LONG_CAP")
        if ask_qty <= 0.0:
            ask_px = None
            reasons.append("MAX_SHORT_CAP")

        return TargetQuotes(
            symbol=book.symbol,
            ts_local_ns=book.ts_local_ns,
            bid_px=bid_px,
            ask_px=ask_px,
            bid_qty=bid_qty,
            ask_qty=ask_qty,
            reservation_px=r_t,
            reason="|".join(reasons),
        )

    def should_requote(
        self,
        new_quote: TargetQuotes,
        book: BookSnapshot,
    ) -> bool:
        """Return True if quotes changed meaningfully, need a safety pull, or exceeded max age."""
        prev = self._last_quotes.get(new_quote.symbol)
        if prev is None:
            return True

        # Always emit immediately on pull/enable transitions or kill-switch
        if (prev.bid_px is None) != (new_quote.bid_px is None):
            return True
        if (prev.ask_px is None) != (new_quote.ask_px is None):
            return True
        if new_quote.bid_px is None and new_quote.ask_px is None:
            return prev.reason != new_quote.reason

        # Safety bypass: if previous resting quote now crosses live BBO, requote immediately
        best_bid = book.bids[0][0] if book.bids else 0.0
        best_ask = book.asks[0][0] if book.asks else float("inf")
        if prev.bid_px is not None and prev.bid_px >= best_ask:
            return True
        if prev.ask_px is not None and prev.ask_px <= best_bid:
            return True

        # Tick-shift threshold check
        spec = self._get_spec(new_quote.symbol)
        min_shift = self.cfg.min_requote_ticks * spec.tick_size - 1e-12
        bid_shifted = (
            prev.bid_px is not None
            and new_quote.bid_px is not None
            and abs(new_quote.bid_px - prev.bid_px) >= min_shift
        )
        ask_shifted = (
            prev.ask_px is not None
            and new_quote.ask_px is not None
            and abs(new_quote.ask_px - prev.ask_px) >= min_shift
        )
        if bid_shifted or ask_shifted:
            return True

        # Size changed materially (e.g., macro CAUTION or toxicity sizing shift)
        if abs(new_quote.bid_qty - prev.bid_qty) > spec.step_size * 0.5:
            return True
        if abs(new_quote.ask_qty - prev.ask_qty) > spec.step_size * 0.5:
            return True

        # Periodic heartbeat refresh
        max_age_ns = int(self.cfg.max_quote_age_ms * 1_000_000)
        return (new_quote.ts_local_ns - prev.ts_local_ns) >= max_age_ns

    def on_tick(
        self,
        book: BookSnapshot,
        signal: SignalState,
        macro: MacroRiskState,
        position: float,
        total_pnl: float = 0.0,
    ) -> TargetQuotes | None:
        """Compute quotes and return TargetQuotes only when requote throttling allows."""
        target = self.compute_quotes(
            book=book,
            signal=signal,
            macro=macro,
            position=position,
            total_pnl=total_pnl,
        )
        if self.should_requote(target, book):
            self._last_quotes[book.symbol] = target
            return target
        return None