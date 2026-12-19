from __future__ import annotations

import argparse
import asyncio
import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp
import yaml
from dotenv import load_dotenv

from alpha_mm.core.events import MacroRiskState

logger = logging.getLogger(__name__)

FRED_RELEASE_DATES_URL = "https://api.stlouisfed.org/fred/release/dates"
FRED_RELEASE_INFO_URL = "https://api.stlouisfed.org/fred/release"


@dataclass(frozen=True)
class ScheduledMacroEvent:
    name: str
    event_utc: datetime
    pre_caution_min: int
    pre_defensive_min: int
    post_defensive_min: int
    post_caution_min: int
    defensive_spread_mult: float | None = None
    defensive_size_mult: float | None = None


def default_normal_state(reason: str = "No imminent macro catalyst") -> MacroRiskState:
    return MacroRiskState(
        risk_mode="NORMAL",
        spread_mult=1.0,
        size_mult=1.0,
        macro_prior_bps=0.0,
        next_event_name="",
        next_event_utc="",
        reason=reason,
        updated_ts=time.time(),
    )


def _parse_hhmm(hhmm: str) -> dt_time:
    parts = hhmm.strip().split(":")
    return dt_time(hour=int(parts[0]), minute=int(parts[1]))


def _parse_utc_iso(iso_str: str) -> datetime:
    cleaned = iso_str.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def combine_local_date_to_utc(release_date: date, hhmm: str, tz_name: str) -> datetime:
    """Convert a FRED release date + local exchange/agency publish time into exact UTC (DST-aware)."""
    tz = ZoneInfo(tz_name)
    local_dt = datetime.combine(release_date, _parse_hhmm(hhmm), tzinfo=tz)
    return local_dt.astimezone(timezone.utc)


class WorldRiskMonitor:
    """
    Isolated FRED API macro risk sidecar.

    Reads config/macro_events.yaml, periodically fetches upcoming scheduled FRED release
    dates, and atomically updates `self.state` (`MacroRiskState`).
    """

    def __init__(
        self,
        config_path: str | Path = "config/macro_events.yaml",
        api_key: str | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.cfg: dict[str, Any] = self._load_config(self.config_path)
        self.api_key: str | None = api_key if api_key is not None else os.getenv("FRED_API_KEY")

        self._modes: dict[str, dict[str, float]] = self.cfg.get(
            "modes",
            {
                "NORMAL": {"spread_mult": 1.0, "size_mult": 1.0, "macro_prior_bps": 0.0},
                "CAUTION": {"spread_mult": 1.5, "size_mult": 0.5, "macro_prior_bps": 0.0},
                "DEFENSIVE": {"spread_mult": 2.5, "size_mult": 0.25, "macro_prior_bps": 0.0},
            },
        )
        self._events: list[ScheduledMacroEvent] = self._load_static_events()
        self.last_successful_refresh: float | None = None
        self.data_status: str = "STATIC_ONLY" if not self.api_key else "NOT_YET_REFRESHED"
        self._state: MacroRiskState = default_normal_state("WorldRiskMonitor initialized")
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []

    @property
    def state(self) -> MacroRiskState:
        """Atomic lock-free read for the hot quoting loop."""
        return self._state

    @property
    def scheduled_events(self) -> list[ScheduledMacroEvent]:
        return list(self._events)

    @staticmethod
    def _load_config(path: Path) -> dict[str, Any]:
        if not path.exists():
            logger.warning("Macro events config not found at %s; running with defaults.", path)
            return {}
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def _load_static_events(self) -> list[ScheduledMacroEvent]:
        events: list[ScheduledMacroEvent] = []
        for entry in self.cfg.get("static_events_utc", []):
            events.append(
                ScheduledMacroEvent(
                    name=str(entry["name"]),
                    event_utc=_parse_utc_iso(str(entry["utc"])),
                    pre_caution_min=int(entry.get("pre_caution_min", 45)),
                    pre_defensive_min=int(entry.get("pre_defensive_min", 10)),
                    post_defensive_min=int(entry.get("post_defensive_min", 15)),
                    post_caution_min=int(entry.get("post_caution_min", 30)),
                    defensive_spread_mult=(
                        float(entry["defensive_spread_mult"])
                        if "defensive_spread_mult" in entry
                        else None
                    ),
                    defensive_size_mult=(
                        float(entry["defensive_size_mult"])
                        if "defensive_size_mult" in entry
                        else None
                    ),
                )
            )
        events.sort(key=lambda e: e.event_utc)
        return events

    def evaluate(self, now_utc: datetime | None = None) -> MacroRiskState:
        """Pure state-machine evaluation against current scheduled events."""
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)

        active_defensive: ScheduledMacroEvent | None = None
        active_caution: ScheduledMacroEvent | None = None
        next_upcoming: ScheduledMacroEvent | None = None

        for ev in self._events:
            def_start = ev.event_utc - timedelta(minutes=ev.pre_defensive_min)
            def_end = ev.event_utc + timedelta(minutes=ev.post_defensive_min)
            cau_start = ev.event_utc - timedelta(minutes=ev.pre_caution_min)
            cau_end = ev.event_utc + timedelta(minutes=ev.post_caution_min)

            if def_start <= now <= def_end:
                if active_defensive is None or ev.event_utc < active_defensive.event_utc:
                    active_defensive = ev
            elif cau_start <= now <= cau_end:
                if active_caution is None or ev.event_utc < active_caution.event_utc:
                    active_caution = ev

            if ev.event_utc >= now and next_upcoming is None:
                next_upcoming = ev

        ref_event = active_defensive or active_caution or next_upcoming
        next_name = ref_event.name if ref_event else ""
        next_utc_iso = ref_event.event_utc.strftime("%Y-%m-%dT%H:%M:%SZ") if ref_event else ""

        if active_defensive is not None:
            m = self._modes["DEFENSIVE"]
            spread_mult = (
                active_defensive.defensive_spread_mult
                if active_defensive.defensive_spread_mult is not None
                else float(m["spread_mult"])
            )
            size_mult = (
                active_defensive.defensive_size_mult
                if active_defensive.defensive_size_mult is not None
                else float(m["size_mult"])
            )
            delta_min = (active_defensive.event_utc - now).total_seconds() / 60.0
            return MacroRiskState(
                risk_mode="DEFENSIVE",
                spread_mult=spread_mult,
                size_mult=size_mult,
                macro_prior_bps=float(m.get("macro_prior_bps", 0.0)),
                next_event_name=active_defensive.name,
                next_event_utc=active_defensive.event_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                reason=f"DEFENSIVE blackout for {active_defensive.name} (T{delta_min:+.1f}m)",
                updated_ts=now.timestamp(),
            )

        if active_caution is not None:
            m = self._modes["CAUTION"]
            delta_min = (active_caution.event_utc - now).total_seconds() / 60.0
            return MacroRiskState(
                risk_mode="CAUTION",
                spread_mult=float(m["spread_mult"]),
                size_mult=float(m["size_mult"]),
                macro_prior_bps=float(m.get("macro_prior_bps", 0.0)),
                next_event_name=active_caution.name,
                next_event_utc=active_caution.event_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                reason=f"CAUTION window for {active_caution.name} (T{delta_min:+.1f}m)",
                updated_ts=now.timestamp(),
            )

        m = self._modes["NORMAL"]
        reason = (
            f"Normal; next catalyst: {next_name} at {next_utc_iso}"
            if next_name
            else "Normal; no scheduled catalyst in horizon"
        )
        return MacroRiskState(
            risk_mode="NORMAL",
            spread_mult=float(m["spread_mult"]),
            size_mult=float(m["size_mult"]),
            macro_prior_bps=float(m.get("macro_prior_bps", 0.0)),
            next_event_name=next_name,
            next_event_utc=next_utc_iso,
            reason=reason,
            updated_ts=now.timestamp(),
        )

    async def refresh_from_fred(self, session: aiohttp.ClientSession | None = None) -> int:
        """Fetch upcoming release dates from FRED API and rebuild the event list."""
        static_events = self._load_static_events()
        if not self.api_key:
            logger.warning("FRED_API_KEY not set; using static macro events only.")
            self.data_status = "STATIC_ONLY"
            self._events = static_events
            self._state = self.evaluate()
            return len(self._events)

        fred_entries = self.cfg.get("fred_releases", [])
        timeout_sec = float(self.cfg.get("request_timeout_sec", 10))
        lookahead_days = int(self.cfg.get("lookahead_days", 30))
        now_utc = datetime.now(timezone.utc)
        min_date = (now_utc - timedelta(days=1)).date()
        max_date = (now_utc + timedelta(days=lookahead_days)).date()

        fetched: list[ScheduledMacroEvent] = []
        owns_session = session is None
        client = session or aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_sec))

        try:
            for entry in fred_entries:
                release_id = int(entry["release_id"])
                params = {
                    "release_id": str(release_id),
                    "api_key": self.api_key,
                    "file_type": "json",
                    "include_release_dates_with_no_data": "true",
                    "sort_order": "desc",
                    "limit": "50",
                }
                try:
                    async with client.get(FRED_RELEASE_DATES_URL, params=params) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"FRED release_id={release_id} returned HTTP {resp.status}")
                        payload = await resp.json()
                        if not isinstance(payload.get("release_dates"), list):
                            raise RuntimeError(f"FRED response missing release_dates for release_id={release_id}")
                except Exception as exc:
                    self.data_status = "DEGRADED_LAST_KNOWN_GOOD" if self.last_successful_refresh else "UNAVAILABLE"
                    logger.warning("FRED refresh incomplete for release_id=%d; preserving prior schedule: %s", release_id, exc)
                    raise RuntimeError(f"FRED refresh failed for release_id={release_id}; prior schedule preserved") from exc

                for row in payload.get("release_dates", []):
                    raw_d = row.get("date")
                    if not raw_d:
                        continue
                    rel_date = date.fromisoformat(raw_d)
                    if not (min_date <= rel_date <= max_date):
                        continue
                    event_utc = combine_local_date_to_utc(
                        rel_date,
                        str(entry.get("publish_time", "08:30")),
                        str(entry.get("timezone", "America/New_York")),
                    )
                    fetched.append(
                        ScheduledMacroEvent(
                            name=str(entry["name"]),
                            event_utc=event_utc,
                            pre_caution_min=int(entry.get("pre_caution_min", 30)),
                            pre_defensive_min=int(entry.get("pre_defensive_min", 10)),
                            post_defensive_min=int(entry.get("post_defensive_min", 10)),
                            post_caution_min=int(entry.get("post_caution_min", 20)),
                            defensive_spread_mult=(
                                float(entry["defensive_spread_mult"])
                                if "defensive_spread_mult" in entry
                                else None
                            ),
                            defensive_size_mult=(
                                float(entry["defensive_size_mult"])
                                if "defensive_size_mult" in entry
                                else None
                            ),
                        )
                    )
                await asyncio.sleep(0.25)  # Gentle pacing across release IDs
        finally:
            if owns_session:
                await client.close()

        merged = sorted(static_events + fetched, key=lambda e: e.event_utc)
        self._events = merged
        self.last_successful_refresh = time.time()
        self.data_status = "OK"
        self._state = self.evaluate()
        logger.info(
            "WorldRiskMonitor refreshed %d scheduled macro events (mode=%s, next=%s)",
            len(merged),
            self._state.risk_mode,
            self._state.next_event_name or "none",
        )
        return len(merged)

    async def _poll_loop(self) -> None:
        poll_interval = float(self.cfg.get("poll_interval_sec", 3600))
        while not self._stop_event.is_set():
            try:
                await self.refresh_from_fred()
            except Exception as exc:
                logger.exception("WorldRiskMonitor poll error (keeping prior schedule): %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=poll_interval)
            except asyncio.TimeoutError:
                pass

    async def _clock_loop(self) -> None:
        tick_sec = float(self.cfg.get("clock_tick_sec", 5))
        while not self._stop_event.is_set():
            self._state = self.evaluate()
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=tick_sec)
            except asyncio.TimeoutError:
                pass

    async def start(self) -> None:
        self._stop_event.clear()
        self._tasks = [
            asyncio.create_task(self._poll_loop(), name="world_risk_poll"),
            asyncio.create_task(self._clock_loop(), name="world_risk_clock"),
        ]

    async def stop(self) -> None:
        self._stop_event.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()


async def _verify_fred_releases(config_path: Path) -> None:
    load_dotenv()
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise RuntimeError("FRED_API_KEY not found in environment or .env")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
        print("Verifying configured FRED release IDs:")
        for entry in cfg.get("fred_releases", []):
            rid = int(entry["release_id"])
            params = {"release_id": str(rid), "api_key": api_key, "file_type": "json"}
            async with session.get(FRED_RELEASE_INFO_URL, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()
            releases = data.get("releases", [])
            official = releases[0]["name"] if releases else "UNKNOWN"
            print(f"  ID {rid:>3} | config='{entry['name']}' | FRED='{official}'")

        monitor = WorldRiskMonitor(config_path=config_path, api_key=api_key)
        await monitor.refresh_from_fred(session=session)
        print(f"\nCurrent MacroRiskState: {monitor.state}")
        print("Next 5 upcoming events (UTC):")
        now = datetime.now(timezone.utc)
        upcoming = [e for e in monitor.scheduled_events if e.event_utc >= now][:5]
        for ev in upcoming:
            print(f"  {ev.event_utc.strftime('%Y-%m-%d %H:%M UTC')}  {ev.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FRED WorldRiskMonitor CLI verification")
    parser.add_argument("--config", type=Path, default=Path("config/macro_events.yaml"))
    parser.add_argument("--verify-releases", action="store_true")
    args = parser.parse_args()
    if args.verify_releases:
        asyncio.run(_verify_fred_releases(args.config))