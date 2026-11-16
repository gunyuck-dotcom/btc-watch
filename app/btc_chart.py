"""Render the weekly BTC analysis as a TradingView-style PNG: candles, channel, retest zone,
Long/Short entry zones, SL and TP lines, and RSI with the latest divergence."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from .btc_report import load_levels  # noqa: E402
from .indicators import rsi  # noqa: E402

BG, PANEL, GRID, TXT, MUTED = "#0b0e14", "#0b0e14", "#1c2230", "#d6dae2", "#7d8696"
UP, DOWN, CH, ZONE = "#26a69a", "#ef5350", "#d4b23a", "#1f6f78"
LONG_C, SHORT_C, SL_C, TP_C = "#2ecc71", "#ff6b6b", "#ff4d4d", "#3ddc97"


def _k(v: float, _: Any = None) -> str:
    return f"{v / 1000:,.0f}k" if v >= 10_000 else f"{v:,.0f}"


def render(df: pd.DataFrame, x: dict[str, Any], out: Path, weeks: int = 78, ahead: int = 14) -> Path:
    df = df[["open", "high", "low", "close"]].iloc[-weeks:]
    full_r = rsi(df["close"]).values
    t = df.index
    w = pd.Timedelta(days=4.2)
    fut = pd.date_range(t[-1], periods=ahead + 1, freq="7D", tz="UTC")[1:]
    x_end = fut[-1]

    fig = plt.figure(figsize=(12, 7.6), dpi=130, facecolor=BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1], hspace=0.04, left=0.07, right=0.86, top=0.92, bottom=0.07)
    ax, ar = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for a in (ax, ar):
        a.set_facecolor(PANEL)
        a.grid(color=GRID, lw=0.6)
        a.tick_params(colors=MUTED, labelsize=8)
        for sp in a.spines.values():
            sp.set_color(GRID)
        a.yaxis.tick_left()

    # candles
    for ti, o, h, lo, c in zip(t, df["open"], df["high"], df["low"], df["close"]):
        col = UP if c >= o else DOWN
        ax.vlines(ti, lo, h, color=col, lw=0.9)
        ax.add_patch(plt.Rectangle((mdates.date2num(ti - w / 2), min(o, c)), mdates.date2num(ti + w / 2) - mdates.date2num(ti - w / 2),
                                   max(abs(c - o), c * 0.0015), color=col, lw=0))

    # channel lines (from the configured anchors), extended into the future
    up, lowl, _ = load_levels()
    tt = list(t) + list(fut)
    ax.plot(tt, [up.at(z) for z in tt], color=CH, lw=1.6, label="Channel")
    ax.plot(tt, [lowl.at(z) for z in tt], color=CH, lw=1.6)

    def band(lo: float, hi: float, color: str, label: str, alpha: float = 0.22) -> None:
        ax.fill_between([t[-1], x_end], lo, hi, color=color, alpha=alpha, lw=0)
        ax.text(x_end, hi, f" {label}", color=color, fontsize=8, va="bottom", ha="right", fontweight="bold")

    def level(y: float, color: str, label: str, ls: str = "--") -> None:
        ax.hlines(y, t[-1], x_end, color=color, lw=1.1, ls=ls)
        ax.annotate(f"{label} {_k(y)}", xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", color=BG, fontsize=8, va="center", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc=color, ec=color))

    L, S = x["long"], x["short"]
    band(L["entry_lo"], L["entry_hi"], LONG_C, "LONG entry zone")
    level(L["sl"], SL_C, "SL long")
    for i, (tp, rr) in enumerate(L["tps"]):
        level(tp, TP_C, f"TP{i + 1} {rr:.1f}R")
    band(S["entry_lo"], S["entry_hi"], SHORT_C,
         "SHORT zone (retest from below)" if x["state"] == "FAILED_BREAKOUT" else "SHORT if weekly close below", alpha=0.18)
    level(S["sl"], "#ff9f43", "SL short", ls=":")
    for i, (tp, rr) in enumerate(S["tps"]):
        ax.hlines(tp, t[-1], x_end, color=SHORT_C, lw=0.8, ls=":")
        ax.text(fut[2], tp, f"short TP{i + 1} {_k(tp)}", color=SHORT_C, fontsize=7, va="bottom")

    # current price tag
    px = x["price"]
    ax.annotate(f"{px:,.0f}", xy=(1.0, px), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                color="white", fontsize=8.5, va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#e04848" if df["close"].iloc[-1] < df["open"].iloc[-1] else UP, ec="none"))
    ax.axhline(px, color="#e04848", lw=0.6, ls=(0, (1, 3)))

    lows = [df["low"].min(), L["sl"], S["sl"]] + [p for p, _ in S["tps"]]
    highs = [df["high"].max()] + [p for p, _ in L["tps"]]
    ax.set_yscale("log")
    ax.set_ylim(min(lows) * 0.93, max(highs) * 1.06)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=np.arange(1, 10) * 1.0, numticks=30))
    ax.yaxis.set_major_formatter(FuncFormatter(_k))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(t[0] - pd.Timedelta(days=7), x_end)
    ax.tick_params(labelbottom=False)

    # RSI + divergence
    ar.plot(t, full_r, color="#c9cdd6", lw=1.2)
    for lvl, ls in ((70, "--"), (50, ":"), (30, "--")):
        ar.axhline(lvl, color=MUTED, lw=0.7, ls=ls)
    ar.fill_between(t, 30, 70, color="#2a2f45", alpha=0.35)
    ar.set_ylim(15, 90)
    ar.set_xlim(ax.get_xlim())
    ar.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    d = x.get("div")
    if d is not None:
        try:
            p1, p2 = pd.Timestamp(d.p1, tz="UTC"), pd.Timestamp(d.p2, tz="UTC")
            if p1 >= t[0]:
                col = LONG_C if d.side == "BULL" else SHORT_C
                ar.plot([p1, p2], [d.rsi1, d.rsi2], color=col, lw=2)
                price1 = df["low"].asof(p1) if d.side == "BULL" else df["high"].asof(p1)
                price2 = df["low"].asof(p2) if d.side == "BULL" else df["high"].asof(p2)
                ax.plot([p1, p2], [price1, price2], color=col, lw=2)
                ar.text(p2, d.rsi2, f"  {'Bullish' if d.side == 'BULL' else 'Bearish'} divergence", color=col, fontsize=8)
        except Exception:
            pass

    state = {"BREAKOUT_RETEST": "Breakout -> RETEST (decision zone)", "BREAKOUT_EXTENDED": "Breakout - extended, wait for pullback",
             "FAILED_BREAKOUT": "FAILED breakout - back inside channel (Long plan cancelled)",
             "IN_CHANNEL": "Inside descending channel", "BREAKDOWN": "Broke below channel"}[x["state"]]
    fig.text(0.07, 0.955, f"BTCUSDT · 1W · close {x['date']}   {px:,.0f}   RSI {x['rsi']:.0f}", color=TXT, fontsize=13, fontweight="bold")
    fig.text(0.07, 0.928, f"{state}   ·   channel top this week {x['upper']:,.0f}  next week {x['upper_next']:,.0f}",
             color=CH, fontsize=9.5)
    tp_txt = " / ".join(_k(p) for p, _ in L["tps"])
    fig.text(0.07, 0.02, f"LONG {_k(L['entry_lo'])}-{_k(L['entry_hi'])}  SL {_k(L['sl'])}  TP {tp_txt}      "
             f"SHORT below {_k(S['entry_hi'])}  SL {_k(S['sl'])}      Educational only - not financial advice",
             color=MUTED, fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG)
    plt.close(fig)
    return out
