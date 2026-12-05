"""Is a bullish / bearish RSI divergence FORMING right now? (4H, 1D, 1W, including the live candle)

    python -m app.div_now            # BTCUSDT (default)
    python -m app.div_now PAXGUSDT

The hourly watcher only alerts CONFIRMED divergences (pivot confirmed k bars later).
This check answers the earlier question "is one building?":
  anchor = most recent confirmed swing low (high) whose RSI was <= 35 (>= 65) within the lookback
  BULL forming   = current low is LOWER than the anchor low, but RSI now is HIGHER than at the anchor
  not yet        = price has not made a lower low (or RSI also made a lower low = momentum still weak)
Writes data/div_now.txt. Educational only.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .btc_watch import DATA, TF, http_json
from .indicators import rsi

LOOK = {"4h": 120, "1d": 120, "1w": 70}


def live(symbol: str, tf: str, limit: int = 600) -> pd.DataFrame:
    base = os.getenv("BINANCE_DATA_URL", "https://api.binance.com").rstrip("/")
    rows = http_json(base + "/api/v3/klines", {"symbol": symbol, "interval": tf, "limit": limit})
    return pd.DataFrame({"open": [float(x[1]) for x in rows], "high": [float(x[2]) for x in rows],
                         "low": [float(x[3]) for x in rows], "close": [float(x[4]) for x in rows],
                         "volume": [float(x[5]) for x in rows]},
                        index=pd.to_datetime([x[0] for x in rows], unit="ms", utc=True))


def pivots(v: np.ndarray, k: int, low: bool) -> list[int]:
    out = []
    for i in range(k, len(v) - k):
        w = v[i - k:i + k + 1]
        if (low and v[i] == w.min()) or (not low and v[i] == w.max()):
            out.append(i)
    return out


def check(df: pd.DataFrame, k: int, look: int, side: str, gap_min: int = 5) -> str:
    low = side == "BULL"
    px = (df["low"] if low else df["high"]).values
    r = rsi(df["close"]).values
    n = len(df)
    lim = 35 if low else 65
    piv = [i for i in pivots(px, k, low) if i >= n - look and i < n - k]
    anchors = [i for i in piv if (r[max(0, i - 1):i + 2].min() <= lim if low else r[max(0, i - 1):i + 2].max() >= lim)]
    j = int(np.argmin(px[-(k + 1):]) if low else np.argmax(px[-(k + 1):])) + n - (k + 1)   # latest extreme (incl. live bar)
    cur_px, cur_r = px[j], r[j]
    anchors = [i for i in anchors if j - i >= gap_min]
    word = "low" if low else "high"
    if not anchors:
        return f"  {side}: no swing {word} with RSI {'<=' if low else '>='} {lim} in the last {look} bars → no divergence setup"
    a = anchors[-1]
    a_r = r[max(0, a - 1):a + 2].min() if low else r[max(0, a - 1):a + 2].max()
    ext = (cur_px < px[a]) if low else (cur_px > px[a])
    mom = (cur_r > a_r + 1) if low else (cur_r < a_r - 1)
    t = lambda i: df.index[i].strftime("%m-%d %H:%M")
    base = (f"anchor {t(a)} {word} {px[a]:,.0f} RSI {a_r:.1f}  →  now {t(j)} {word} {cur_px:,.0f} RSI {cur_r:.1f}")
    if ext and mom:
        verdict = "✅ FORMING (price lower low, RSI higher low) · not confirmed until the pivot holds k bars"
    elif ext and not mom:
        verdict = "❌ no: price lower AND RSI lower (momentum still weak)"
    else:
        verdict = f"⏳ not yet: price has not broken the anchor {word} {px[a]:,.0f}"
    deepest = (min if low else max)(anchors, key=lambda i: r[i])
    extra = ""
    if deepest != a:
        d_r = r[deepest]
        extra = (f"\n      vs extreme-RSI anchor {t(deepest)} {word} {px[deepest]:,.0f} RSI {d_r:.1f}: "
                 + ("price lower & RSI higher → divergence vs that swing"
                    if ((cur_px < px[deepest]) if low else (cur_px > px[deepest])) and ((cur_r > d_r) if low else (cur_r < d_r))
                    else "no divergence vs that swing"))
    return f"  {side}: {verdict}\n      {base}{extra}"


def cutter_checklist(w: pd.DataFrame) -> list[str]:
    """Cutter Trade's 4 entry conditions (post 5 Dec 2026), measured on the weekly chart incl. the live week."""
    now = pd.Timestamp.now(tz="UTC")
    r = rsi(w["close"]).values
    n = len(w)
    # 1) volume: live week pro-rated to a full week vs the median of the previous 52 weeks
    frac = min(1.0, max(0.05, (now - w.index[-1]).total_seconds() / (7 * 86400)))
    v_now = w["volume"].iloc[-1] / frac
    v_med = float(w["volume"].iloc[-53:-1].median())
    v_ratio = v_now / v_med
    peak_i = int(w["volume"].iloc[:-1].values.argmax())
    vol_ok = v_ratio >= 2.0
    # 2) weekly RSI oversold
    os_ok = r[-1] < 30
    # 3) RSI accumulation: lowest weekly low of the last 3 bars vs the deepest-RSI swing low of the last 70 weeks
    j = int(np.argmin(w["low"].values[-3:])) + n - 3
    piv = [i for i in pivots(w["low"].values, 2, True) if n - 70 <= i < n - 2 and j - i >= 5]
    if piv:
        a = min(piv, key=lambda i: r[i])
        div_ok = w["low"].iloc[j] < w["low"].iloc[a] and r[j] > r[a] + 1
        div_txt = (f"anchor {w.index[a]:%Y-%m-%d} low {w['low'].iloc[a]:,.0f} RSI {r[a]:.1f} → now low {w['low'].iloc[j]:,.0f} RSI {r[j]:.1f}")
    else:
        div_ok, div_txt = False, "no swing low to compare"
    # 4) structure reversal: a weekly CLOSE above the last lower-high made before the newest low
    m = int(np.argmin(w["low"].values[-26:])) + n - 26
    highs = [i for i in pivots(w["high"].values, 2, False) if i < m]
    if highs:
        lh = highs[-1]
        lh_px = float(w["high"].iloc[lh])
        closed = w["close"].iloc[m + 1:n - 1]           # closed weeks after the low
        st_ok = bool((closed > lh_px).any())
        st_txt = f"last lower-high {w.index[lh]:%Y-%m-%d} {lh_px:,.0f} · newest low {w.index[m]:%Y-%m-%d} {w['low'].iloc[m]:,.0f}"
    else:
        st_ok, st_txt = False, "no lower-high found"
    mark = lambda ok: "✅" if ok else "❌"
    return ["\n[CUTTER CHECKLIST · weekly]",
            f"  {mark(vol_ok)} 1) Volume ชัดเจน: สัปดาห์นี้ (ประมาณเต็มสัปดาห์) {v_now:,.0f} BTC = {v_ratio:.1f}× ค่ากลาง 52 สัปดาห์ ({v_med:,.0f})"
            f" · ต้อง ≥ 2× · สูงสุดในข้อมูล {w['volume'].iloc[peak_i]:,.0f} ({w.index[peak_i]:%Y-%m-%d})",
            f"  {mark(div_ok)} 2) RSI แรงซื้อสะสม (Bullish Div): {div_txt}",
            f"  {mark(st_ok)} 3) โครงสร้างกลับตัว: ต้องมีแท่ง Weekly ปิดเหนือยอดล่าสุดที่ต่ำลง · {st_txt}",
            f"  {mark(os_ok)} 4) RSI Weekly Oversold (< 30): ตอนนี้ {r[-1]:.1f}",
            f"  ผ่าน {sum([vol_ok, div_ok, st_ok, os_ok])}/4 · แท่ง Weekly นี้ยังไม่ปิด (ปิดจันทร์ 07:00 เวลาไทย)"]


def run(symbol: str = "BTCUSDT") -> str:
    lines = [f"Divergence check {symbol} · {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC (live candle included)"]
    for tf in ("4h", "1d", "1w"):
        df = live(symbol, tf)
        k = TF[tf][1].k
        r = rsi(df["close"]).values
        lines.append(f"\n[{tf.upper()}] price {df['close'].iloc[-1]:,.0f} · RSI {r[-1]:.1f} · bar opened {df.index[-1]:%m-%d %H:%M} UTC · pivot k={k}")
        g = TF[tf][1].gap_min
        lines.append(check(df, k, LOOK[tf], "BULL", g))
        lines.append(check(df, k, LOOK[tf], "BEAR", g))
    try:
        lines += cutter_checklist(live(symbol, "1w", 1000))
    except Exception as e:
        lines.append(f"checklist failed: {e}")
    text = "\n".join(lines)
    (DATA / "div_now.txt").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(run(sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"))
