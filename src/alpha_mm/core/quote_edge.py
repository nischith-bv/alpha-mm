"""Per-side quote bounds after maker fees, measured against the current mid."""

import math


def edge_price_bounds(mid: float, maker_fee: float, min_edge_bps: float) -> tuple[float, float]:
    """Return the maximum buy price and minimum sell price.

    Each side retains half the configured round-trip edge after its own fee.
    Fees are charged on the order price.
    """
    if not all(math.isfinite(x) for x in (mid, maker_fee, min_edge_bps)):
        raise ValueError("Quote edge inputs must be finite")
    if mid <= 0 or not 0 <= maker_fee < 1 or min_edge_bps < 0:
        raise ValueError("Invalid quote edge inputs")
    edge = mid * min_edge_bps * 0.5e-4
    return (mid - edge) / (1 + maker_fee), (mid + edge) / (1 - maker_fee)


def meets_side_edge(price: float, bound: float, *, buy: bool, mid: float) -> bool:
    """Allow only floating-point noise at the bound."""
    tolerance = max(abs(mid), 1.0) * 1e-12
    return price <= bound + tolerance if buy else price >= bound - tolerance
