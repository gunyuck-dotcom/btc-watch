"""Cutter Trade's entry conditions as a measurable weekly checklist + the Fibo 78.6% zone.

Conditions (Cutter post, 5 Dec 2026): play only when ALL are true
  1) Volume clearly expands (here: week volume >= 2x the median of the previous 52 weeks)
  2) Weekly RSI shows accumulation = regular bullish divergence (price lower low, RSI higher low)
  3) Structure turns: a weekly CLOSE above the last lower-high made before the newest low
  4) Weekly RSI oversold (< 30)
Plus his Fibo idea: 78.6% retracement of 15.5k -> 126.6k (~39.3-39.5k). In 2022 the bottom came ~12% BELOW
the 78.6% line on the second low (with divergence), so the watch zone is 35k-41k.

Pure functions on a weekly DataFrame with columns open/high/low/close/volume. Educational only.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .indicators import rsi

FIB_ANCHORS = (15487.40, 126596.42)
ZONE = (35000.0, 41000.0)


def fib_786() -> float:
    lo, hi = FIB_ANCHORS
    return hi - (hi - lo) * 0.786


def pivots(v: np.ndarray, k: int, low: bool) -> list[int]:
    out = []
    for i in range(k, len(v) - k):
        w = v[i - k:i + k + 1]
        if (low and v[i] == w.min()) or (not low and v[i] == w.max()):
            out.append(i)
    return out


def evaluate(w: pd.DataFrame, price: float, closed_only: bool = True) -> dict[str, Any]:
    now = pd.Timestamp.now(tz="UTC")
    w = w.copy()
    live_week = len(w) and w.index[-1] + pd.Timedelta(days=7) > now
    if closed_only and live_week:
        w = w.iloc[:-1]
        live_week = False
    r = rsi(w["close"]).values
    n = len(w)
    # 1) volume
    frac = min(1.0, max(0.15, (now - w.index[-1]).total_seconds() / (7 * 86400))) if live_week else 1.0
    v_now = float(w["volume"].iloc[-1]) / frac
    v_med = float(w["volume"].iloc[-53:-1].median())
    v_ratio = v_now / v_med if v_med else 0.0
    vol_ok = v_ratio >= 2.0
    # 2) bullish divergence vs the deepest-RSI swing low of the last 70 weeks
    j = int(np.argmin(w["low"].values[-3:])) + n - 3
    piv = [i for i in pivots(w["low"].values, 2, True) if n - 70 <= i < n - 2 and j - i >= 5]
    if piv:
        a = min(piv, key=lambda i: r[i])
        div_ok = bool(w["low"].iloc[j] < w["low"].iloc[a] and r[j] > r[a] + 1)
        div_txt = f"จุดเทียบ {w.index[a]:%Y-%m-%d} โลว์ {w['low'].iloc[a]:,.0f} RSI {r[a]:.1f} → ล่าสุด {w['low'].iloc[j]:,.0f} RSI {r[j]:.1f}"
    else:
        div_ok, div_txt = False, "ยังไม่มีสวิงโลว์ให้เทียบ"
    # 3) structure: weekly close above the last lower-high before the newest (26-week) low
    m = int(np.argmin(w["low"].values[-26:])) + n - 26
    highs = [i for i in pivots(w["high"].values, 2, False) if i < m]
    if highs:
        lh_px = float(w["high"].iloc[highs[-1]])
        closed = w["close"].iloc[m + 1:n - (1 if live_week else 0)]
        st_ok = bool((closed > lh_px).any())
        st_txt = f"ต้องปิด Weekly เหนือ {lh_px:,.0f} (ยอดล่าสุดก่อนโลว์ {w['low'].iloc[m]:,.0f})"
    else:
        st_ok, st_txt = False, "ยังไม่มียอดให้เทียบ"
    # 4) oversold
    os_ok = bool(r[-1] < 30)
    f786 = fib_786()
    in_zone = ZONE[0] <= price <= ZONE[1]
    items = [
        {"key": "volume", "label": "Volume ขึ้นชัด (≥ 2× ค่ากลาง 52 สัปดาห์)", "ok": vol_ok,
         "detail": f"{v_ratio:.1f}× ({v_now:,.0f} vs {v_med:,.0f} BTC)" + (" · ประมาณเต็มสัปดาห์" if live_week else "")},
        {"key": "div", "label": "RSI Weekly แรงซื้อสะสม (Bullish Div)", "ok": div_ok, "detail": div_txt},
        {"key": "structure", "label": "โครงสร้างกลับตัว", "ok": st_ok, "detail": st_txt},
        {"key": "oversold", "label": "RSI Weekly Oversold (< 30)", "ok": os_ok, "detail": f"RSI {r[-1]:.1f}"},
    ]
    return {"items": items, "passed": sum(i["ok"] for i in items), "div_ok": div_ok, "rsi": float(r[-1]),
            "fib786": f786, "zone": ZONE, "in_zone": in_zone, "price": price,
            "dist_fib": (price / f786 - 1) * 100, "week": str(w.index[-1].date()), "live": bool(live_week)}


def lines(ev: dict[str, Any]) -> list[str]:
    z0, z1 = ev["zone"]
    out = [f"📋 เช็กลิสต์ Cutter (Weekly{' · รวมแท่งที่ยังไม่ปิด' if ev['live'] else ' · แท่งที่ปิดแล้ว'}): ผ่าน {ev['passed']}/4"]
    out += [f"{'✅' if i['ok'] else '❌'} {i['label']} · {i['detail']}" for i in ev["items"]]
    out.append(f"📍 Fibo 78.6% ≈ {ev['fib786']:,.0f} · โซนเฝ้า {z0:,.0f}–{z1:,.0f} · ราคา {ev['price']:,.0f} "
               + ("อยู่ในโซนแล้ว" if ev["in_zone"] else f"ห่างเส้น {ev['dist_fib']:+.1f}%"))
    if ev["in_zone"] and ev["div_ok"]:
        out.append("⭐ ครบเงื่อนไข Cutter: โซน 78.6% + Bullish Div")
    elif ev["in_zone"]:
        out.append("⏳ ถึงโซนแล้วแต่ยังไม่มี Div = ตามแผน Cutter ยังไม่เล่น")
    return out
