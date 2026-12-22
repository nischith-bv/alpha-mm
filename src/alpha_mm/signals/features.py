from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

from alpha_mm.core.events import BookSnapshot, TradeEvent


@dataclass(frozen=True)
class FeatureConfig:
    trade_window_sec: float = 10.0
    sigma_halflife_sec: float = 60.0
    sigma_fast_halflife_sec: float = 5.0
    min_sigma_rel: float = 5e-5
    max_tick_return: float = 0.02
    ofi_halflife_sec: float = 3.0
    kappa_halflife_sec: float = 30.0
    toxicity_trade_imb_thresh: float = 0.70
    toxicity_min_trade_notional: float = 25_000.0
    toxicity_vol_ratio: float = 2.5
    min_dt_sec: float = 0.05
    toxicity_min_trade_notional_by_symbol: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FeatureVector:
    """Raw + normalized microstructure features passed into AlphaModel and offline calibration."""

    symbol: str
    ts_local_ns: int
    mid: float
    spread: float
    micro_offset_bps: float
    obi_l1: float
    obi_l5: float
    obi_l10: float
    ofi: float
    ofi_norm: float
    trade_imbalance: float
    trade_notional_window: float
    sigma: float          # Price units / sqrt(s)
    sigma_rel: float      # Dimensionless return vol / sqrt(s)
    sigma_fast_rel: float
    kappa: float          # 1 / price units
    toxic: bool
    ret_30s_bps: float = 0.0
    ret_60s_bps: float = 0.0


def compute_obi(
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
    depth: int,
) -> float:
    bid_vol = sum(qty for _, qty in bids[:depth])
    ask_vol = sum(qty for _, qty in asks[:depth])
    denom = bid_vol + ask_vol
    if denom <= 0.0:
        return 0.0
    return (bid_vol - ask_vol) / denom


def _ewma_alpha(dt_sec: float, halflife_sec: float) -> float:
    if halflife_sec <= 0.0 or dt_sec <= 0.0:
        return 1.0
    return 1.0 - math.exp(-math.log(2.0) * dt_sec / halflife_sec)


class SymbolFeatureState:
    """Online O(1)-amortized feature tracker for a single symbol."""

    def __init__(self, symbol: str, config: FeatureConfig | None = None) -> None:
        self.symbol = symbol
        self.cfg = config or FeatureConfig()

        # Book state for OFI & volatility
        self._prev_ts_ns: int | None = None
        self._prev_mid: float | None = None
        self._prev_best_bid: tuple[float, float] | None = None
        self._prev_best_ask: tuple[float, float] | None = None

        # Smoothed OFI & depth scale
        self._ewma_ofi: float = 0.0
        self._ewma_top_qty: float = 0.0

        # EWMA realized variance (dimensionless return^2 / sec)
        init_var = self.cfg.min_sigma_rel ** 2
        self._ewma_var_slow: float = init_var
        self._ewma_var_fast: float = init_var

        # Online kappa: tracks EWMA trade penetration distance from mid (in price units)
        self._ewma_penetration: float | None = None
        self._last_trade_ts_ns: int | None = None

        # Sliding window of (ts_ns, signed_qty, abs_qty, notional)
        self._trades: deque[tuple[int, float, float, float]] = deque()
        self._signed_vol: float = 0.0
        self._total_vol: float = 0.0
        self._total_notional: float = 0.0

        self._last_mid: float = 0.0
        self._last_spread: float = 0.0
        self._last_features: FeatureVector | None = None
        # (ts_local_ns, mid) sampled at <= 1 Hz for trailing 30s/60s returns
        self._mid_history: deque[tuple[int, float]] = deque()
        self._last_hist_ns: int = -1

    @property
    def last_features(self) -> FeatureVector | None:
        return self._last_features

    def _evict_old_trades(self, now_ns: int) -> None:
        cutoff_ns = now_ns - int(self.cfg.trade_window_sec * 1e9)
        while self._trades and self._trades[0][0] < cutoff_ns:
            _, s_qty, a_qty, notional = self._trades.popleft()
            self._signed_vol -= s_qty
            self._total_vol -= a_qty
            self._total_notional -= notional
        # Clamp floating-point drift when window empties
        if not self._trades:
            self._signed_vol = 0.0
            self._total_vol = 0.0
            self._total_notional = 0.0

    def on_trade(self, trade: TradeEvent) -> None:
        """
        Update rolling trade-flow imbalance and fill-intensity proxy (kappa).

        Binance aggTrade direction rule:
          - is_buyer_maker == True  -> buyer was resting maker -> aggressive SELL (-qty)
          - is_buyer_maker == False -> buyer was taker         -> aggressive BUY  (+qty)
        """
        sign = -1.0 if trade.is_buyer_maker else 1.0
        signed_qty = sign * trade.qty
        notional = trade.price * trade.qty

        self._trades.append((trade.ts_local_ns, signed_qty, trade.qty, notional))
        self._signed_vol += signed_qty
        self._total_vol += trade.qty
        self._total_notional += notional
        self._evict_old_trades(trade.ts_local_ns)

        # Update penetration distance d = |trade_price - mid| for MLE kappa = 1 / E[d]
        if self._last_mid > 0.0:
            floor_d = max(0.5 * self._last_spread, self._last_mid * 5e-5)
            penetration = max(abs(trade.price - self._last_mid), floor_d)
            if self._ewma_penetration is None:
                self._ewma_penetration = penetration
            else:
                dt_sec = 0.1
                if self._last_trade_ts_ns is not None and trade.ts_local_ns > self._last_trade_ts_ns:
                    dt_sec = (trade.ts_local_ns - self._last_trade_ts_ns) * 1e-9
                alpha = _ewma_alpha(dt_sec, self.cfg.kappa_halflife_sec)
                self._ewma_penetration = (1.0 - alpha) * self._ewma_penetration + alpha * penetration
        self._last_trade_ts_ns = trade.ts_local_ns

    def on_book(self, book: BookSnapshot) -> FeatureVector:
        """Update L2 book-derived features and return an immutable FeatureVector."""
        self._evict_old_trades(book.ts_local_ns)

        mid = book.mid
        spread = max(book.spread, 0.0)
        self._last_mid = mid
        self._last_spread = spread

        dt_sec = 0.0
        if self._prev_ts_ns is not None and book.ts_local_ns > self._prev_ts_ns:
            dt_sec = (book.ts_local_ns - self._prev_ts_ns) * 1e-9

        # 1. Micro-price offset in bps
        micro_offset_bps = ((book.micro_price - mid) / mid) * 1e4 if mid > 0.0 else 0.0

        # 2. Multi-level Order Book Imbalance
        obi_l1 = book.obi_l1
        obi_l5 = book.obi_l5
        obi_l10 = compute_obi(book.bids, book.asks, depth=10)

        # 3. Cont-Kukanov-Stoikov L1 Order Flow Imbalance (OFI)
        best_bid = book.bids[0] if book.bids else None
        best_ask = book.asks[0] if book.asks else None
        raw_ofi = 0.0
        if (
            best_bid is not None
            and best_ask is not None
            and self._prev_best_bid is not None
            and self._prev_best_ask is not None
        ):
            pb_cur, qb_cur = best_bid
            pb_prev, qb_prev = self._prev_best_bid
            pa_cur, qa_cur = best_ask
            pa_prev, qa_prev = self._prev_best_ask

            if pb_cur > pb_prev:
                delta_bid = qb_cur
            elif pb_cur == pb_prev:
                delta_bid = qb_cur - qb_prev
            else:
                delta_bid = -qb_prev

            if pa_cur > pa_prev:
                delta_ask = -qa_prev
            elif pa_cur == pa_prev:
                delta_ask = qa_cur - qa_prev
            else:
                delta_ask = qa_cur

            raw_ofi = delta_bid - delta_ask

        if best_bid is not None and best_ask is not None:
            top_qty = 0.5 * (best_bid[1] + best_ask[1])
            alpha_ofi = _ewma_alpha(max(dt_sec, 0.1), self.cfg.ofi_halflife_sec)
            if self._ewma_top_qty <= 0.0:
                self._ewma_top_qty = max(top_qty, 1e-9)
                self._ewma_ofi = raw_ofi
            else:
                self._ewma_top_qty = (1.0 - alpha_ofi) * self._ewma_top_qty + alpha_ofi * max(top_qty, 1e-9)
                self._ewma_ofi = (1.0 - alpha_ofi) * self._ewma_ofi + alpha_ofi * raw_ofi

        # Bounded dimensionless OFI in (-1, 1) via tanh
        ofi_ratio = self._ewma_ofi / max(self._ewma_top_qty, 1e-9)
        ofi_norm = math.tanh(ofi_ratio)

        # 4. EWMA Realized Volatility (slow & fast)
        if self._prev_mid is not None and self._prev_mid > 0.0 and mid > 0.0 and dt_sec > 0.0:
            log_ret = math.log(mid / self._prev_mid)
            log_ret = max(-self.cfg.max_tick_return, min(self.cfg.max_tick_return, log_ret))
            inst_var = (log_ret * log_ret) / max(dt_sec, self.cfg.min_dt_sec)

            a_slow = _ewma_alpha(dt_sec, self.cfg.sigma_halflife_sec)
            a_fast = _ewma_alpha(dt_sec, self.cfg.sigma_fast_halflife_sec)
            self._ewma_var_slow = (1.0 - a_slow) * self._ewma_var_slow + a_slow * inst_var
            self._ewma_var_fast = (1.0 - a_fast) * self._ewma_var_fast + a_fast * inst_var

        min_var = self.cfg.min_sigma_rel ** 2
        sigma_rel = math.sqrt(max(self._ewma_var_slow, min_var))
        sigma_fast_rel = math.sqrt(max(self._ewma_var_fast, min_var))
        sigma_abs = sigma_rel * mid

        # 5. Online kappa (1 / price units), clamped to sensible relative bounds
        default_penetration = max(spread, mid * 2e-4, 1e-8)
        penetration = self._ewma_penetration if self._ewma_penetration is not None else default_penetration
        # Bound penetration between 0.5 bps and 50 bps of mid so kappa stays well-conditioned
        min_pen = max(mid * 5e-5, 1e-8)
        max_pen = max(mid * 5e-3, min_pen * 10.0)
        penetration = max(min_pen, min(max_pen, penetration))
        kappa = 1.0 / penetration

        # 6. Rolling trade-flow imbalance
        trade_imb = (self._signed_vol / self._total_vol) if self._total_vol > 1e-12 else 0.0
        trade_imb = max(-1.0, min(1.0, trade_imb))

        # 6b. Trailing 30s / 60s mid returns (bps) for mean-reversion signal
        ret_30s_bps = 0.0
        ret_60s_bps = 0.0
        if mid > 0.0:
            if book.ts_local_ns - self._last_hist_ns >= 1_000_000_000:
                self._mid_history.append((book.ts_local_ns, mid))
                self._last_hist_ns = book.ts_local_ns
            hist_cutoff = book.ts_local_ns - 65_000_000_000
            while len(self._mid_history) > 1 and self._mid_history[0][0] < hist_cutoff:
                self._mid_history.popleft()
            t30 = book.ts_local_ns - 30_000_000_000
            t60 = book.ts_local_ns - 60_000_000_000
            m30 = m60 = None
            for hts, hmid in self._mid_history:
                if hts <= t60:
                    m60 = hmid
                if hts <= t30:
                    m30 = hmid
                elif m30 is not None:
                    break
            if m30 is not None and m30 > 0.0:
                ret_30s_bps = (mid / m30 - 1.0) * 1e4
            if m60 is not None and m60 > 0.0:
                ret_60s_bps = (mid / m60 - 1.0) * 1e4

        # 7. Toxicity flag: one-sided heavy tape OR sudden realized volatility regime spike
        one_sided_sweep = (
            abs(trade_imb) >= self.cfg.toxicity_trade_imb_thresh
            and self._total_notional >= self.cfg.toxicity_min_trade_notional
        )
        vol_spike = (sigma_fast_rel / max(sigma_rel, self.cfg.min_sigma_rel)) >= self.cfg.toxicity_vol_ratio
        toxic = one_sided_sweep or vol_spike

        self._prev_ts_ns = book.ts_local_ns
        self._prev_mid = mid
        self._prev_best_bid = best_bid
        self._prev_best_ask = best_ask

        fv = FeatureVector(
            symbol=self.symbol,
            ts_local_ns=book.ts_local_ns,
            mid=mid,
            spread=spread,
            micro_offset_bps=micro_offset_bps,
            obi_l1=obi_l1,
            obi_l5=obi_l5,
            obi_l10=obi_l10,
            ofi=self._ewma_ofi,
            ofi_norm=ofi_norm,
            trade_imbalance=trade_imb,
            trade_notional_window=self._total_notional,
            sigma=sigma_abs,
            sigma_rel=sigma_rel,
            sigma_fast_rel=sigma_fast_rel,
            kappa=kappa,
            toxic=toxic,
            ret_30s_bps=ret_30s_bps,
            ret_60s_bps=ret_60s_bps,
        )
        self._last_features = fv
        return fv


class FeatureEngine:
    """Multi-symbol registry managing independent SymbolFeatureState instances."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.cfg = config or FeatureConfig()
        self._states: dict[str, SymbolFeatureState] = {}

    def _get_state(self, symbol: str) -> SymbolFeatureState:
        state = self._states.get(symbol)
        if state is None:
            override = self.cfg.toxicity_min_trade_notional_by_symbol.get(symbol.upper())
            cfg = (
                replace(self.cfg, toxicity_min_trade_notional=float(override))
                if override is not None
                else self.cfg
            )
            state = SymbolFeatureState(symbol, cfg)
            self._states[symbol] = state
        return state

    def on_trade(self, trade: TradeEvent) -> None:
        self._get_state(trade.symbol).on_trade(trade)

    def on_book(self, book: BookSnapshot) -> FeatureVector:
        return self._get_state(book.symbol).on_book(book)

    def get_last(self, symbol: str) -> FeatureVector | None:
        state = self._states.get(symbol)
        return state.last_features if state is not None else None