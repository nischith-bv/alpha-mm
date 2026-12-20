from __future__ import annotations

import asyncio

import pytest

from alpha_mm.execution.paper_sim import PaperExecutionEngine, PaperSimConfig
from alpha_mm.signals.features import FeatureConfig


def test_latency_range_is_reproducible_and_within_bounds() -> None:
    cfg = PaperSimConfig(min_latency_ms=80, max_latency_ms=150, random_seed=123)
    a = PaperExecutionEngine(cfg)
    b = PaperExecutionEngine(cfg)
    # Exercise the same RNG path used by quote scheduling without depending on market data.
    def sample(engine: PaperExecutionEngine) -> list[float]:
        out = []
        for _ in range(20):
            lo, hi = engine.config.min_latency_ms, engine.config.max_latency_ms
            out.append(engine._rng.uniform(lo, hi))
        return out
    vals_a, vals_b = sample(a), sample(b)
    assert vals_a == vals_b
    assert all(80 <= x <= 150 for x in vals_a)


def test_invalid_latency_range_rejected() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        PaperExecutionEngine(PaperSimConfig(min_latency_ms=200, max_latency_ms=100))


def test_recorder_restores_batch_after_write_failure(monkeypatch, tmp_path) -> None:
    pytest.importorskip("pyarrow")
    from alpha_mm.recorder.parquet_sink import ParquetRecorder

    async def run() -> None:
        recorder = ParquetRecorder(output_dir=tmp_path)
        recorder._book_rows.append({"symbol": "SOLUSDT"})

        def fail(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(recorder, "_write_batch_sync", fail)
        with pytest.raises(OSError, match="disk full"):
            await recorder.flush()
        assert len(recorder._book_rows) == 1
        assert recorder.write_failures == 1
        assert "disk full" in (recorder.last_error or "")

    asyncio.run(run())


def test_fred_partial_failure_preserves_last_known_schedule(tmp_path) -> None:
    import asyncio
    from datetime import datetime, timezone
    import yaml
    from alpha_mm.signals.world_risk import ScheduledMacroEvent, WorldRiskMonitor

    class Response:
        status = 503
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def json(self):
            return {}

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    async def run() -> None:
        config = tmp_path / "macro.yaml"
        config.write_text(yaml.safe_dump({"fred_releases": [{"release_id": 10, "name": "CPI"}]}))
        monitor = WorldRiskMonitor(config_path=config, api_key="test")
        prior = ScheduledMacroEvent(
            "Prior event", datetime(2027, 1, 1, tzinfo=timezone.utc), 30, 10, 10, 20
        )
        monitor._events = [prior]
        with pytest.raises(RuntimeError, match="prior schedule preserved"):
            await monitor.refresh_from_fred(session=Session())
        assert monitor.scheduled_events == [prior]
        assert monitor.data_status == "UNAVAILABLE"

    asyncio.run(run())


def test_paper_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="Unknown PaperSimConfig"):
        PaperSimConfig.from_dict({"latency_ms": 100, "typo_latency": 10})
