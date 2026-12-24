# v5 Research Plan & Pass/Fail Criteria

## Fixed Simulator Errors (Re-Baselined Before v5)
1. **Wire-order execution (`apply_actions_in_wire_order: true`):** In-flight cancels/replaces execute in arrival order even when a newer quote is queued on the wire.
2. **Strict print-through fills (`strict_print_through_fill: true`):** Same-side trades printing strictly through a resting limit price fill remaining quantity within the position cap (exact exchange price-time priority).
3. **Replay parity (`scripts/replay_backtest.py`):** Matches live settings (`80-150 ms` latency range, `random_seed: 7`, `edge_entry_only`, `dust_notional_usd: 25.0`, per-symbol overrides).

## Pass / Fail Rule (Before Any Real-Money Consideration)
- **Minimum duration:** `>= 7 days` continuous live paper run (and `>= 300 fills` per symbol across both calm and volatile regimes).
- **Primary edge criterion:** **Net bps/turn after `0.02%` maker fees `> 0.0` per symbol** (independently on `SOLUSDT`, `SUIUSDT`, `NEARUSDT`).
- **Risk criterion:** **Max portfolio drawdown `< $75.00`** (half of the `$150` kill-switch) during normal + spike regimes.
- **Control criterion:** v5 (`SOL`+`SUI`+`NEAR`, vol gate + resize threshold) must **beat simultaneous v4 control** (`config/v4_control.yaml`, same fixed simulator, no vol gate) on **both** risk-adjusted return and drawdown over the exact same UTC window.

## Frozen v5 Candidate Parameters
- **Trading (3 calibrated symbols):**
  - `SOLUSDT`: `min_edge_bps: 2.0`, `max_entry_sigma_bps: 2.0`, `$250 / $1,500 cap`
  - `SUIUSDT`: `min_edge_bps: 2.0`, `max_entry_sigma_bps: 2.0`, `$250 / $1,500 cap`
  - `NEARUSDT` *(paper candidate, smaller size)*: `min_edge_bps: 0.5`, `max_entry_sigma_bps: 1.5`, `$100 / $600 cap`
- **Volatility breaker:** 60s EWMA `sigma / mid * 1e4` + `vol_gate_fast_ret_bps: 40.0` (10s trigger), `vol_gate_exit_ratio: 0.80` hysteresis, `vol_gate_min_hold_sec: 30.0`, `vol_gate_size_mult: 0.5`, `vol_gate_max_notional_mult: 0.5`.
- **Queue preservation:** `min_requote_qty_frac: 0.15`.
- **Record-only (for v6 calibration):** `LTCUSDT`, `UNIUSDT`, `DOGEUSDT`, `INJUSDT`, `WIFUSDT` (`APTUSDT` dropped after confirming `$561/10s` thin flow).
- **Per-fill logging:** `fill_context` SQLite table records `role`, `sigma_bps`, `alpha_bps`, `vol_gate_active`, `fast_ret_10s_bps`, and `pos_before_usd` on every fill.

## Known Caveats
- The initial `Dec 22` spike thresholds (`1.5 / 2.0 / 2.5`) were discovered on that spike; **true out-of-sample validation** comes from the reserved/forward holdout run via `scripts/validate_v5_oos.py` and the live simultaneous v4-control vs v5 run.
- `NEARUSDT` promotion rests on an encouraging 12h replay (`34 fills`, `+$0.55` at `vol_ro_1.5bps`) and stays sized down (`$100 / $600`) until `>= 300` live paper fills confirm edge.
