"""Macro layer: economic-event calendar (FOMC / CPI / NFP), event blackout windows, and FRED rate/dollar regime.

Rules (reduce-only):
  • Inside a blackout window around a high-impact release → no NEW entries
  • Within EVENT_CAUTION_H hours before a release → risk × 0.5
  • Rates/dollar tightening (2Y yield +25bp in 20d, broad dollar +2% in 20d) → risk × 0.75
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import aiohttp

log = logging.getLogger("macro")
ET = ZoneInfo("America/New_York")
EVENTS_FILE = Path(os.getenv("EVENTS_FILE", Path(__file__).with_name("events.json")))

# hours before / after each release in which the bot opens nothing new
BLACKOUT = {
    "FOMC": (float(os.getenv("FOMC_BLACKOUT_BEFORE_H", 12)), float(os.getenv("FOMC_BLACKOUT_AFTER_H", 6))),
    "CPI": (float(os.getenv("CPI_BLACKOUT_BEFORE_H", 4)), float(os.getenv("CPI_BLACKOUT_AFTER_H", 2))),
    "NFP": (float(os.getenv("NFP_BLACKOUT_BEFORE_H", 4)), float(os.getenv("NFP_BLACKOUT_AFTER_H", 2))),
}
CAUTION_H = float(os.getenv("EVENT_CAUTION_H", 24))


@dataclass(frozen=True)
class Event:
    type: str
    at: datetime          # UTC
    note: str
    sep: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "at": self.at.isoformat(), "note": self.note, "sep": self.sep}


def load_events(path: Path = EVENTS_FILE) -> list[Event]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for e in data["events"]:
        hh, mm = map(int, e["time_et"].split(":"))
        y, mo, d = map(int, e["date"].split("-"))
        local = datetime(y, mo, d, hh, mm, tzinfo=ET)   # zoneinfo handles EST/EDT switch
        out.append(Event(e["type"], local.astimezone(timezone.utc), e.get("note", ""), bool(e.get("sep"))))
    return sorted(out, key=lambda x: x.at)


@dataclass
class EventStatus:
    blackout: Optional[Event] = None
    caution: Optional[Event] = None
    next_events: list[Event] = field(default_factory=list)
    calendar_stale: bool = False

    @property
    def risk_multiplier(self) -> float:
        if self.blackout:
            return 0.0
        return 0.5 if self.caution else 1.0

    def reasons(self) -> list[str]:
        r = []
        if self.blackout:
            r.append(f"Blackout: {self.blackout.type} {self.blackout.at:%d %b %H:%M} UTC — ไม่เปิดสถานะใหม่")
        elif self.caution:
            r.append(f"{self.caution.type} ภายใน {CAUTION_H:.0f} ชม. ({self.caution.at:%d %b %H:%M} UTC) — ลดความเสี่ยงครึ่งหนึ่ง")
        if self.calendar_stale:
            r.append("ปฏิทินเศรษฐกิจใกล้หมด — อัปเดต events.json")
        return r


def event_status(events: list[Event], now: Optional[datetime] = None) -> EventStatus:
    now = now or datetime.now(timezone.utc)
    st = EventStatus()
    for ev in events:
        before, after = BLACKOUT.get(ev.type, (2.0, 1.0))
        if ev.at - timedelta(hours=before) <= now <= ev.at + timedelta(hours=after):
            st.blackout = st.blackout or ev
        elif now < ev.at <= now + timedelta(hours=CAUTION_H):
            st.caution = st.caution or ev
    st.next_events = [e for e in events if e.at >= now][:6]
    st.calendar_stale = not events or events[-1].at < now + timedelta(days=45)
    return st


# ───────────────────────── FRED (optional, free key) ─────────────────────────
FRED_SERIES = {"DFF": "Fed Funds (effective)", "DGS2": "US 2Y yield", "DGS10": "US 10Y yield",
               "DTWEXBGS": "Broad US Dollar index"}


@dataclass
class MacroRegime:
    label: str = "UNKNOWN"
    risk_multiplier: float = 1.0
    data: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


async def fetch_fred(session: aiohttp.ClientSession, api_key: str, series: str, n: int = 120) -> list[tuple[str, float]]:
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {"series_id": series, "api_key": api_key, "file_type": "json", "sort_order": "desc", "limit": str(n)}
    async with session.get(url, params=params) as r:
        r.raise_for_status()
        obs = (await r.json())["observations"]
    out = [(o["date"], float(o["value"])) for o in obs if o["value"] not in (".", "")]
    return out[::-1]


def classify_macro(series: dict[str, list[tuple[str, float]]]) -> MacroRegime:
    """Pure function — easy to test. Uses ~20 business-day and ~90-day changes."""
    m = MacroRegime(label="NEUTRAL")

    def chg(name: str, lookback: int, pct: bool = False) -> Optional[float]:
        s = series.get(name) or []
        if len(s) <= lookback:
            return None
        a, b = s[-1 - lookback][1], s[-1][1]
        return (b / a - 1) * 100 if pct else b - a

    d2y, dusd, dff90 = chg("DGS2", 20), chg("DTWEXBGS", 20, pct=True), chg("DFF", 60)
    m.data = {"fed_funds": series.get("DFF", [(None, None)])[-1][1] if series.get("DFF") else None,
              "y2_change_20d": d2y, "usd_change_20d_pct": dusd, "fed_funds_change_60d": dff90}
    tight = 0
    if d2y is not None and d2y >= 0.25:
        tight += 1
        m.reasons.append(f"Yield 2 ปีขึ้น {d2y:+.2f}% ใน 20 วัน — ตลาดคาด Fed ตึงตัว")
    if dusd is not None and dusd >= 2.0:
        tight += 1
        m.reasons.append(f"ดอลลาร์แข็งค่า {dusd:+.1f}% ใน 20 วัน — กดดันสินทรัพย์เสี่ยง")
    if dff90 is not None and dff90 >= 0.2:
        tight += 1
        m.reasons.append(f"Fed ขึ้นดอกเบี้ย ({dff90:+.2f}%) ในช่วงล่าสุด")
    if dff90 is not None and dff90 <= -0.2:
        m.reasons.append(f"Fed ลดดอกเบี้ย ({dff90:+.2f}%) ในช่วงล่าสุด — สภาพคล่องผ่อนคลาย")
    if tight >= 2:
        m.label, m.risk_multiplier = "TIGHTENING", 0.75
    elif tight == 1:
        m.label, m.risk_multiplier = "MILD_TIGHTENING", 0.9
    elif dff90 is not None and dff90 <= -0.2:
        m.label = "EASING"
    return m


async def macro_regime(session: aiohttp.ClientSession, api_key: str) -> MacroRegime:
    if not api_key:
        return MacroRegime(label="NO_DATA", reasons=["ไม่ได้ตั้ง FRED_API_KEY — ข้ามการวิเคราะห์ดอกเบี้ย/ดอลลาร์"])
    data: dict[str, list[tuple[str, float]]] = {}
    for sid in FRED_SERIES:
        try:
            data[sid] = await fetch_fred(session, api_key, sid)
        except Exception as e:
            log.warning("FRED %s failed: %s", sid, e)
    return classify_macro(data)
