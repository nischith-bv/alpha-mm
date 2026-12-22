from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR

from alpha_mm.core.events import BookSnapshot, MacroRiskState, SignalState, TargetQuotes
from alpha_mm.core.quote_edge import edge_price_bounds, meets_side_edge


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
    enforce_side_edge: bool = True
    enforce_side_edge_mode: str | None = None  # "both" | "entry_only" | "none"
    inventory_skew_bps_at_limit: float | None = None
    alpha_pull_bps: float | None = None
    toxic_reduce_only: bool = False
    no_flip_on_reduce: bool = False
    dust_notional_usd: float = 0.0
    exit_min_edge_bps: float | None = None
    symbols: dict[str, SymbolSpec] = field(
        default_factory=lambda: {
            "SOLUSDT": SymbolSpec(tick_size=0.01, step_size=0.01, min_qty=0.01),
            "SUIUSDT": SymbolSpec(tick_size=0.0001, step_size=0.1, min_qty=0.1),
        }
    )

    @property
    def resolved_edge_mode(self) -> str:
        if self.enforce_side_edge_mode is not None:
            return self.enforce_side_edge_mode.lower()
        return "both" if self.enforce_side_edge else "none"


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
        skew = self.cfg.inventory_skew_bps_at_limit
        if skew is not None and (not math.isfinite(skew) or skew < 0 or self.cfg.max_notional_usd <= 0):
            raise ValueError("Inventory skew requires a finite nonnegative value and positive limit")
        if self.cfg.resolved_edge_mode not in {"both", "entry_only", "none"}:
            raise ValueError(f"Invalid enforce_side_edge_mode: {self.cfg.resolved_edge_mode!r}")
        if self.cfg.alpha_pull_bps is not None and (
            not math.isfinite(self.cfg.alpha_pull_bps) or self.cfg.alpha_pull_bps < 0
        ):
            raise ValueError("alpha_pull_bps must be finite and nonnegative")
        if not math.isfinite(self.cfg.dust_notional_usd) or self.cfg.dust_notional_usd < 0:
            raise ValueError("dust_notional_usd must be finite and nonnegative")
        if self.cfg.exit_min_edge_bps is not None and (
            not math.isfinite(self.cfg.exit_min_edge_bps) or self.cfg.exit_min_edge_bps < 0
        ):
            raise ValueError("exit_min_edge_bps must be finite and nonnegative")
        self._peak_pnl: float = 0.0
        self._drawdown: float = 0.0
        self._kill_switch_tripped: bool = False
        self._last_quotes: dict[str, TargetQuotes] = {}

    @property
    def kill_switch_tripped(self) -> bool:
        return self._kill_switch_tripped

    @property
    def peak_pnl(self) -> float:
        return self._peak_pnl

    @property
    def drawdown(self) -> float:
        return self._drawdown

    def check_drawdown(self, total_pnl: float) -> bool:
        """Update the shared portfolio high-water mark and latch on breach."""
        if not math.isfinite(total_pnl):
            self._kill_switch_tripped = True
            return True
        self._peak_pnl = max(self._peak_pnl, total_pnl)
        self._drawdown = self._peak_pnl - total_pnl
        if self._drawdown >= self.cfg.max_drawdown_usd:
            self._kill_switch_tripped = True
        return self._kill_switch_tripped

    def reset_kill_switch(self, current_pnl: float = 0.0) -> None:
        self._kill_switch_tripped = False
        self._peak_pnl = current_pnl
        self._drawdown = 0.0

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
        if not all(math.isfinite(x) and x > 0 for x in (s_t, best_bid, best_ask)) or best_bid >= best_ask:
            return TargetQuotes(book.symbol, book.ts_local_ns, None, None, 0, 0, 0, "INVALID_BOOK")
        if not all(math.isfinite(x) for x in (
            signal.alpha_hat, signal.sigma, signal.kappa, macro.macro_prior_bps,
            macro.spread_mult, macro.size_mult, position,
        )):
            return TargetQuotes(book.symbol, book.ts_local_ns, None, None, 0, 0, s_t, "INVALID_SIGNAL")

        # 1. Reservation Price (r_t)
        alpha_macro = s_t * macro.macro_prior_bps * 1e-4
        gamma = max(self.cfg.gamma, 1e-9)
        sigma_sq_tau = (signal.sigma ** 2) * self.cfg.tau_sec
        if self.cfg.inventory_skew_bps_at_limit is None:
            inventory_skew = position * gamma * sigma_sq_tau
        else:
            max_base = self.cfg.max_notional_usd / s_t
            inventory_skew = (
                s_t * self.cfg.inventory_skew_bps_at_limit * 1e-4 * position / max_base
            )
        r_t = s_t + signal.alpha_hat + alpha_macro - inventory_skew

        # 2. Drawdown kill-switch check
        self.check_drawdown(total_pnl)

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

        # Reservation skew can move one side inside the fee floor.
        # In "both" mode, clamp both sides; in "entry_only" mode, clamp only the
        # inventory-increasing side (treating residual dust below dust_notional_usd
        # as flat so dust never waives entry guards for a full opposite-side flip).
        edge_mode = self.cfg.resolved_edge_mode
        pos_notional = abs(position) * s_t
        is_material = pos_notional >= self.cfg.dust_notional_usd if self.cfg.dust_notional_usd > 0 else True
        long_pos = is_material and position > spec.min_qty * 0.5
        short_pos = is_material and position < -spec.min_qty * 0.5
        if edge_mode in {"both", "entry_only"}:
            max_bid, min_ask = edge_price_bounds(s_t, self.cfg.maker_fee, self.cfg.min_edge_bps)
            if edge_mode == "both" or not short_pos:
                bid_px = min(bid_px, round_down_tick(max_bid, spec.tick_size))
            elif self.cfg.exit_min_edge_bps is not None:
                exit_bid, _ = edge_price_bounds(s_t, 0.0, self.cfg.exit_min_edge_bps)
                bid_px = min(bid_px, round_down_tick(exit_bid, spec.tick_size))
            if edge_mode == "both" or not long_pos:
                ask_px = max(ask_px, round_up_tick(min_ask, spec.tick_size))
            elif self.cfg.exit_min_edge_bps is not None:
                _, exit_ask = edge_price_bounds(s_t, 0.0, self.cfg.exit_min_edge_bps)
                ask_px = max(ask_px, round_up_tick(exit_ask, spec.tick_size))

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

        # Remaining capacity on each side (clamp reducing side to |position| when no_flip_on_reduce)
        buy_room = max(0.0, max_inv_base - position)
        sell_room = max(0.0, max_inv_base + position)
        raw_bid_qty = min(base_qty, abs(position)) if (self.cfg.no_flip_on_reduce and short_pos) else min(base_qty, buy_room)
        raw_ask_qty = min(base_qty, abs(position)) if (self.cfg.no_flip_on_reduce and long_pos) else min(base_qty, sell_room)

        bid_qty = round_qty_step(raw_bid_qty, spec.step_size, spec.min_qty)
        ask_qty = round_qty_step(raw_ask_qty, spec.step_size, spec.min_qty)

        if self.cfg.toxic_reduce_only and signal.toxic:
            reasons.append("REDUCE_ONLY")
            if not short_pos:
                bid_qty = 0.0
            if not long_pos:
                ask_qty = 0.0

        if self.cfg.alpha_pull_bps is not None:
            alpha_bps = (signal.alpha_hat / s_t) * 1e4
            if not short_pos and alpha_bps < -self.cfg.alpha_pull_bps:
                bid_qty = 0.0
                reasons.append("ALPHA_PULL_BID")
            if not long_pos and alpha_bps > self.cfg.alpha_pull_bps:
                ask_qty = 0.0
                reasons.append("ALPHA_PULL_ASK")

        if bid_qty <= 0.0:
            bid_px = None
            if "MAX_LONG_CAP" not in reasons and buy_room < spec.min_qty:
                reasons.append("MAX_LONG_CAP")
        if ask_qty <= 0.0:
            ask_px = None
            if "MAX_SHORT_CAP" not in reasons and sell_room < spec.min_qty:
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
        position: float = 0.0,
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
        edge_mode = self.cfg.resolved_edge_mode
        if edge_mode in {"both", "entry_only"} and math.isfinite(book.mid) and book.mid > 0:
            spec_e = self._get_spec(new_quote.symbol)
            is_material = (abs(position) * book.mid) >= self.cfg.dust_notional_usd if self.cfg.dust_notional_usd > 0 else True
            long_pos = is_material and position > spec_e.min_qty * 0.5
            short_pos = is_material and position < -spec_e.min_qty * 0.5
            max_bid, min_ask = edge_price_bounds(book.mid, self.cfg.maker_fee, self.cfg.min_edge_bps)
            if (edge_mode == "both" or not short_pos) and prev.bid_px is not None:
                if not meets_side_edge(prev.bid_px, max_bid, buy=True, mid=book.mid):
                    return True
            if (edge_mode == "both" or not long_pos) and prev.ask_px is not None:
                if not meets_side_edge(prev.ask_px, min_ask, buy=False, mid=book.mid):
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
        if self.should_requote(target, book, position=position):
            self._last_quotes[book.symbol] = target
            return target
        return None
