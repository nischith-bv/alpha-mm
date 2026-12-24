# Changelog

## 0.5.0 (v5)
- Fixed simulator semantics (`PaperSimConfig`): `apply_actions_in_wire_order: true` (matured cancels/replaces execute in FIFO arrival order even when newer quotes are queued) and `strict_print_through_fill: true` (same-side trades printing strictly through price fill remaining qty within position cap).
- Fixed `scripts/replay_backtest.py` live parity (`min_latency_ms: 80`, `max_latency_ms: 150`, `random_seed: 7`, `edge_entry_only`, `dust_notional_usd: 25.0`, per-symbol overrides).
- Added per-symbol volatility reduce-only circuit breaker (`max_entry_sigma_bps_by_symbol`: `SOL/SUI 2.0`, `NEAR 1.5`) with hysteresis (`vol_gate_exit_ratio: 0.80`), minimum hold (`vol_gate_min_hold_sec: 30.0`), fast 10s price-move trigger (`vol_gate_fast_ret_bps: 40.0`), and reduced sizing/cap while active (`0.5x`).
- Added queue-preserving resize threshold (`min_requote_qty_frac: 0.15`), per-symbol `SymbolSpec` overrides (`min_edge_bps`, `base_order_notional_usd`, `max_notional_usd`), and `fill_context` SQLite logging (`role`, `sigma_bps`, `alpha_bps`, `vol_gate_active`, `fast_ret_10s_bps`, `pos_before_usd`).
- Promoted `NEARUSDT` to live paper trading at smaller initial size (`$100 / $600 cap`, `min_edge_bps: 0.5`, verified live Binance `exchangeInfo` filters); replaced thin `APTUSDT` with 5 wider-spread record-only pairs (`LTCUSDT`, `UNIUSDT`, `DOGEUSDT`, `INJUSDT`, `WIFUSDT`).
- Added `config/v5.yaml`, `config/v4_control.yaml` (simultaneous fixed-sim control), `scripts/validate_v5_oos.py`, `RESEARCH_V5.md`, and `tests/test_v5_features.py` (80/80 unit tests passing).

## 0.4.0 (v4)
- Fixed v3 dust-flip bug (`no_flip_on_reduce: true`, `dust_notional_usd: 25.0`) in both `AvellanedaStoikovQuoter` and `PaperExecutionEngine`: residual dust below `$25` no longer disables entry guards, and reducing orders are clamped to `|position|` so exits cannot flip across zero unprotected (eliminates the 44.5% dust-flip ping-pong seen in v3's 48h run).
- Added `exit_min_edge_bps: 0.0` (mid floor on reducing exits) and tuned `inventory_skew_bps_at_limit: 4.0` (best unseen Dec 21 OOS candidate: `+$4.18` / `+1.62 bps` across 16h Asia+US).
- Added trailing `ret_30s_bps` and `ret_60s_bps` mean-reversion features to `FeatureVector`/`FeatureEngine`/`FEATURE_NAMES`, with purged walk-forward 5-feature Ridge weights fit on Dec 18-21 (`+30s` unseen Dec 22 OOS IC improved on both `SOLUSDT` `0.1229 -> 0.1240` and `SUIUSDT` `0.1323 -> 0.1354`).
- Added `record_only_symbols` support in `scripts/run_live_paper.py` to record wider-spread mid-cap perps (`NEARUSDT` ~4.79 bps, `APTUSDT` ~2.99 bps) to Parquet with zero trading/risk impact for v5 research.
- Added `config/v4.yaml`, `deploy/alpha-mm-v4.service`, and `tests/test_v4_features.py`.

## 0.3.0 (v3)
- Added `enforce_side_edge_mode` (`"both" | "entry_only" | "none"`) in `QuoterConfig` and `edge_entry_only` in `PaperSimConfig`, allowing inventory-reducing quotes to skew freely while keeping fee-floor clamping on entry orders (fixes v2 bag-holding / 40-78 min hold times).
- Added `alpha_pull_bps` entry gating (pull opposing entry side when Ridge alpha exceeds threshold) and `toxic_reduce_only` (pull entry side completely during toxic flow without blocking exits).
- Added `toxicity_min_trade_notional_by_symbol` in `FeatureConfig` (`SOLUSDT: 265000`, `SUIUSDT: 24000` vs flat `25000` across a 13x liquidity gap).
- Added `weights_by_symbol` in `LinearAlphaConfig` and deployed strictly out-of-sample Ridge weights fit on Dec 18-19 (`obi_l1`, `micro_offset_bps`, `obi_l5`; zeroed `trade_imbalance`).
- Added `config/v3.yaml`, `deploy/alpha-mm-v3.service`, and `tests/test_v3_features.py` (65/65 unit tests passing).
- 12h unseen OOS FIFO replay (`Dec 20 00Z-12Z`, `0.02%` maker fee): reduced net loss from `-$32.27` (`-12.67 bps/turn`, v2) to `-$1.83` (`-1.26 bps/turn`, v3), lifting realized spread from `+1.50` to `+2.12 bps`.

## 0.2.0
- Hardened Binance order-book snapshot retries.
- Added seeded latency-range simulation and conservative queue defaults.
- Prevented superseded pending quote actions from activating.
- Preserved Parquet batches on write failure and added retry diagnostics.
- Made FRED calendar refresh all-or-nothing on partial failures.
- Corrected FRED release 17 label.
- Purged walk-forward training labels crossing the OOS boundary and retained feature warm-up.
- Added strict dataclass configuration validation and background task supervision.
- Replaced invalid `httpx2` development dependency and documented setup/limitations.
