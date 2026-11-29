"""Does RSI divergence work on GOLD, and does the weekly trend filter help?

    python -m app.research_gold          # prints tables and writes data/research_gold.txt

Data
  • Gold futures GC=F from Yahoo: weekly + daily, 2000 → now (many regimes: 2000s bull, 2011–15 bear, 2019+ bull)
  • PAXGUSDT 4H from Binance (2020 → now), the instrument the live watcher uses
  • BTCUSDT 4H / 1D from Binance (2019 → now) for the same trend-filter test with the EMA proxy

Method (same as the BTC research)
  • Signals from weekly_div.find_signals (regular divergence, RSI 30/70, three entry modes)
  • Managed trade: stop = extreme ± 0.5 ATR, breakeven at +1R, 3×ATR trailing, horizon cap → R_runner
  • Baseline: RANDOM entries, same side and stop distance (10 per signal)
  • Trend filter: weekly bias from EMA20W/EMA50W of the last CLOSED week before entry (no look-ahead)
Results are history, not a promise. Educational only.
"""
from __future__ import annotations

import io
import json
import time
import urllib.request
from contextlib import redirect_stdout
from typing import Any

import numpy as np
import pandas as pd

from .btc_watch import DATA, TF, klines
from .gold_report import bias_series
from .weekly_div import DivSignal, find_signals, print_table, random_baseline, summarize

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36"}


def yahoo(sym: str, interval: str, start: str = "2000-01-01") -> pd.DataFrame:
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={int(time.time())}"
           f"&interval={interval}&includeAdjustedClose=false&events=")
    last: Exception = RuntimeError("no attempt")
    for i in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                js = json.loads(r.read().decode())
            res = js["chart"]["result"][0]
            q = res["indicators"]["quote"][0]
            df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")},
                              index=pd.to_datetime(res["timestamp"], unit="s", utc=True)).astype(float).dropna()
            df = df[(df["high"] >= df["low"]) & (df["close"] > 0)]
            df = df[~df.index.duplicated(keep="last")].sort_index()
            step = 7 if interval == "1wk" else 1
            if len(df) and (pd.Timestamp.now(tz="UTC") - df.index[-1]).days < step:
                df = df.iloc[:-1]
            return df
        except Exception as e:
            last = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"Yahoo {sym} {interval}: {last}")


def tag_alignment(sigs: list[DivSignal], weekly: pd.DataFrame) -> list[tuple[DivSignal, str]]:
    b = bias_series(weekly)
    closes = weekly.index + pd.Timedelta(days=7)
    out = []
    for s in sigs:
        t = pd.Timestamp(s.entry_time, tz="UTC")
        i = int(np.searchsorted(closes.values, np.datetime64(t.tz_localize(None)), side="right")) - 1
        bias = b.iloc[i] if i >= 0 else "NEUTRAL"
        counter = (bias == "BEAR" and s.side == "BULL") or (bias == "BULL" and s.side == "BEAR")
        out.append((s, "counter" if counter else "aligned"))
    return out


def split_table(title: str, tagged: list[tuple[DivSignal, str]]) -> None:
    print(f"\n--- {title}: weekly trend filter split (EMA20W/50W) ---")
    print(f"{'side':<5} {'mode':<10} {'group':<8} {'n':>4} {'2R<SL':>7} {'avgR':>6} {'PF':>5}")
    for side in ("BULL", "BEAR"):
        for mode in ("immediate", "break", "third"):
            for grp in ("aligned", "counter"):
                xs = [s for s, g in tagged if s.side == side and s.mode == mode and g == grp]
                if not xs:
                    continue
                m = summarize(xs)
                f = lambda v: "–" if v is None else str(v)
                print(f"{side:<5} {mode:<10} {grp:<8} {m['n']:>4} {f(m['hit_2R_%']) + '%':>7} {f(m['avg_R_runner']):>6} {f(m['PF_runner']):>5}")
    for grp in ("aligned", "counter"):
        rr = [s.R_runner for s, g in tagged if g == grp and s.R_runner is not None]
        if rr:
            pf = sum(x for x in rr if x > 0) / -sum(x for x in rr if x < 0) if any(x < 0 for x in rr) else float("inf")
            print(f"ALL   {grp:<19} n={len(rr):>3}  avgR {np.mean(rr):+.2f}  totalR {sum(rr):+.1f}  PF {pf:.2f}")


def by_year(title: str, sigs: list[DivSignal]) -> None:
    rows: dict[str, list[float]] = {}
    for s in sigs:
        if s.R_runner is not None:
            rows.setdefault(s.entry_time[:4], []).append(s.R_runner)
    print(f"\n--- {title}: R by year (all non-random signals) ---")
    print("  " + "  ".join(f"{y}:{sum(v):+.1f}({len(v)})" for y, v in sorted(rows.items())))


def run() -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Gold divergence research · run {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC")
        gw = yahoo("GC=F", "1wk")
        gd = yahoo("GC=F", "1d")
        print(f"GC=F weekly {gw.index[0]:%Y-%m-%d} → {gw.index[-1]:%Y-%m-%d} ({len(gw)} bars) · daily {len(gd)} bars")
        start_ms = int(pd.Timestamp("2020-08-01", tz="UTC").timestamp() * 1000)
        p4 = klines("4h", start_ms=start_ms, symbol="PAXGUSDT", market="spot")
        print(f"PAXGUSDT 4h {p4.index[0]:%Y-%m-%d} → {p4.index[-1]:%Y-%m-%d} ({len(p4)} bars)")

        for name, df, tf in (("GOLD 1W (GC=F)", gw, "1w"), ("GOLD 1D (GC=F)", gd, "1d"), ("GOLD 4H (PAXG)", p4, "4h")):
            cfg = TF[tf][1]
            sigs = find_signals("GOLD", "gold", df, cfg)
            base = random_baseline("GOLD", "gold", df, sigs, per_signal=10, cfg=cfg)
            print_table(name, sigs + base)
            if tf != "1w":
                split_table(name, tag_alignment(sigs, gw))
            by_year(name, sigs)

        b_start = int(pd.Timestamp("2019-09-08", tz="UTC").timestamp() * 1000)
        bw = klines("1w", start_ms=int(pd.Timestamp("2017-08-14", tz="UTC").timestamp() * 1000), symbol="BTCUSDT", market="spot")
        for tf in ("4h", "1d"):
            bdf = klines(tf, start_ms=b_start, symbol="BTCUSDT", market="spot")
            sigs = find_signals("BTC", "btc", bdf, TF[tf][1])
            split_table(f"BTC {tf.upper()} (EMA proxy)", tag_alignment(sigs, bw))
        print("\nอ่านผล: avgR > 0 และ PF > 1.3 พร้อมชนะ RANDOM ชัดเจน = มีแววจริง · n < 15 = ตัวอย่างน้อย อย่าเชื่อมาก")
    text = buf.getvalue()
    (DATA / "research_gold.txt").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(run())
