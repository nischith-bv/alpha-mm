from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from alpha_mm.core.events import BookSnapshot, SignalState, TradeEvent
from alpha_mm.signals.features import FeatureConfig, FeatureEngine, FeatureVector

FEATURE_NAMES: tuple[str, ...] = (
    "micro_offset_bps",
    "obi_l1",
    "obi_l5",
    "obi_l10",
    "ofi_norm",
    "trade_imbalance",
    "ret_30s_bps",
    "ret_60s_bps",
)


@dataclass(frozen=True)
class LinearAlphaConfig:
    max_alpha_bps: float = 3.0
    intercept_bps: float = 0.0
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "micro_offset_bps": 0.35,
            "obi_l1": 0.30,
            "obi_l5": 0.45,
            "obi_l10": 0.20,
            "ofi_norm": 0.40,
            "trade_imbalance": 0.60,
        }
    )
    weights_by_symbol: dict[str, dict[str, float]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> LinearAlphaConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            max_alpha_bps=float(data.get("max_alpha_bps", 3.0)),
            intercept_bps=float(data.get("intercept_bps", 0.0)),
            weights={k: float(v) for k, v in data["weights"].items()},
        )

    def to_json(self, path: str | Path) -> None:
        payload = {
            "max_alpha_bps": self.max_alpha_bps,
            "intercept_bps": self.intercept_bps,
            "weights": self.weights,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def extract_feature_array(fv: FeatureVector) -> list[float]:
    """Ordered numeric feature vector matching FEATURE_NAMES for offline Ridge training."""
    return [
        fv.micro_offset_bps,
        fv.obi_l1,
        fv.obi_l5,
        fv.obi_l10,
        fv.ofi_norm,
        fv.trade_imbalance,
        fv.ret_30s_bps,
        fv.ret_60s_bps,
    ]


class LinearMicrostructureAlpha:
    """
    Bounded linear short-horizon drift model (Cartea-Jaimungal alpha_hat).

    Implements both:
      - predict_from_features(fv) -> SignalState (clean decoupling for ML/ONNX swaps)
      - on_trade(trade) / on_book(book) -> SignalState (convenience stateful adapter)
    """

    def __init__(
        self,
        alpha_config: LinearAlphaConfig | None = None,
        feature_config: FeatureConfig | None = None,
        feature_engine: FeatureEngine | None = None,
    ) -> None:
        self.cfg = alpha_config or LinearAlphaConfig()
        self.feature_engine = feature_engine or FeatureEngine(feature_config)
        self._w = tuple(float(self.cfg.weights.get(name, 0.0)) for name in FEATURE_NAMES)
        self._w_by_symbol: dict[str, tuple[float, ...]] = {
            sym.upper(): tuple(float(wmap.get(name, 0.0)) for name in FEATURE_NAMES)
            for sym, wmap in self.cfg.weights_by_symbol.items()
        }

    def on_trade(self, trade: TradeEvent) -> None:
        self.feature_engine.on_trade(trade)

    def on_book(self, book: BookSnapshot) -> SignalState:
        fv = self.feature_engine.on_book(book)
        return self.predict_from_features(fv)

    # Alias for AlphaModel protocols that call `predict(book)` or `update(book)`
    predict = on_book

    def predict_alpha_bps(self, fv: FeatureVector) -> float:
        vals = extract_feature_array(fv)
        weights = self._w_by_symbol.get(fv.symbol.upper(), self._w)
        raw_bps = self.cfg.intercept_bps + sum(w * x for w, x in zip(weights, vals))
        cap = abs(self.cfg.max_alpha_bps)
        return max(-cap, min(cap, raw_bps))

    def predict_from_features(self, fv: FeatureVector) -> SignalState:
        alpha_bps = self.predict_alpha_bps(fv)
        alpha_hat = fv.mid * alpha_bps * 1e-4  # Price units ($)
        return SignalState(
            symbol=fv.symbol,
            ts_local_ns=fv.ts_local_ns,
            mid=fv.mid,
            alpha_hat=alpha_hat,
            sigma=fv.sigma,
            kappa=fv.kappa,
            toxic=fv.toxic,
            obi_l5=fv.obi_l5,
            ofi=fv.ofi,
            trade_imbalance=fv.trade_imbalance,
        )


class ZeroAlphaModel(LinearMicrostructureAlpha):
    """Pure Avellaneda-Stoikov baseline (alpha_hat = 0.0) for A/B replay comparisons."""

    def __init__(
        self,
        feature_config: FeatureConfig | None = None,
        feature_engine: FeatureEngine | None = None,
    ) -> None:
        zero_cfg = LinearAlphaConfig(
            max_alpha_bps=0.0,
            intercept_bps=0.0,
            weights={name: 0.0 for name in FEATURE_NAMES},
        )
        super().__init__(
            alpha_config=zero_cfg,
            feature_config=feature_config,
            feature_engine=feature_engine,
        )