"""Liquidation bursts around an entry (docs/HYPOTHESES.md R2, F1).

On 17 Nov - 31 Dec 2026 grinds entered right after a burst of liquidations won 28.5% (the other side being liquidated) and
29.6% (market-wide burst) against 36.2% otherwise, and trading the opposite way lost as well: whipsaws, not reversals.
So a burst is a reason to stay out, never a reason to enter. Definitions are R2's, frozen.
"""
from __future__ import annotations

import numpy as np

from .db import DB

DAY, HOUR, MIN, BAR = 86_400_000, 3_600_000, 60_000, 300_000
W15 = 15 * MIN
COIN_X, COIN_MIN_USD, ONE_SIDED = 5.0, 10_000.0, 0.70
MARKET_Q, LOOKBACK, MARKET_MIN_DAYS = 0.95, 7 * DAY, 2


def started(db: DB) -> int | None:
    """When the recording began (None: no liquidations table or no rows yet)."""
    try:
        r = db.query("SELECT MIN(ts) AS t FROM liquidations")
    except Exception:
        return None
    return int(r[0]["t"]) if r and r[0]["t"] is not None else None


def coin_burst(db: DB, sym: str, ts: int, start: int | None) -> bool | None:
    """One-sided liquidations of this coin in the last 15 minutes, >= 5x its median 15 minutes of the past week and
    >= $10,000. None while there is less than a day of recordings."""
    if start is None or ts - start < DAY:
        return None
    a = max(ts - LOOKBACK, start)
    rows = db.query("SELECT ts, side, usd FROM liquidations WHERE symbol=? AND ts>=? AND ts<?", (sym, a, ts))
    if not rows:
        return False
    t = np.array([r["ts"] for r in rows])
    usd = np.array([r["usd"] or 0.0 for r in rows])
    shorts = np.array([r["side"] == "short_liq" for r in rows])
    n = int((ts - a) // W15)
    q = np.bincount(((ts - 1 - t) // W15).clip(0, n - 1), usd, n)
    last = t >= ts - W15
    s, l = float(usd[last & shorts].sum()), float(usd[last & ~shorts].sum())
    return max(s, l) >= max(COIN_X * float(np.median(q[1:])), COIN_MIN_USD) and max(s, l) >= ONE_SIDED * (s + l)


def market_burst(db: DB, ts: int, start: int | None) -> bool | None:
    """One-sided USDT-perp liquidations of the last hour above the trailing 7-day 95th percentile (hourly sums every
    5 minutes). None while there are less than two days of recordings."""
    if start is None or ts - start < MARKET_MIN_DAYS * DAY + HOUR:
        return None
    a = max(ts - LOOKBACK - HOUR, start)
    n = int((ts - a) // BAR)
    a = ts - n * BAR
    bins = {"long_liq": np.zeros(n), "short_liq": np.zeros(n)}
    for r in db.query("SELECT (ts - ?) / ? AS b, side, SUM(usd) AS u FROM liquidations WHERE ts>=? AND ts<? "
                      "AND symbol LIKE '%USDT' GROUP BY b, side", (a, BAR, a, ts)):
        bins[r["side"]][int(r["b"])] = r["u"] or 0.0
    roll = {k: np.convolve(v, np.ones(12), "valid") for k, v in bins.items()}
    tot = roll["long_liq"] + roll["short_liq"]
    now = tot[-1]
    return bool(now > 0 and now >= np.quantile(tot[:-1], MARKET_Q) and
                max(roll["long_liq"][-1], roll["short_liq"][-1]) >= ONE_SIDED * now)


def annotate(db: DB, rows: list[dict], ts: int) -> None:
    """Sets r["liq_coin"], r["liq_market"] and r["calm"] (None = not enough recordings to tell)."""
    if not rows:
        return
    start = started(db)
    mk = market_burst(db, ts, start)
    for r in rows:
        r["liq_market"] = mk
        r["liq_coin"] = coin_burst(db, r["symbol"], ts, start)
        r["calm"] = None if mk is None or r["liq_coin"] is None else not (mk or r["liq_coin"])
