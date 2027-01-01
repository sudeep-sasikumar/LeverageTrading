"""R1 (docs/HYPOTHESES.md): put the coins Binance has since closed back into the study.

python -m research.r1_universe  ->  research_data/delisted.sqlite (hourly + daily candles while they traded),
research_data/r1_events.parquet (every early-grind moment of the year, closed coins included), docs/results/r1_universe.txt
"""
import asyncio

import pandas as pd

from research.common import DAY, EVENTS, HOUR, LOCAL_DB, RD, YEAR_NOW, Tee

from lts import grindlab as G
from lts.db import DB
from lts.exchanges import Binance

DEAD_DB = RD / "delisted.sqlite"
T0 = YEAR_NOW - 425 * DAY
COLS = ("symbol", "ts", "o", "h", "l", "c", "v", "qv", "trades", "tbv", "tbqv")


async def fetch(db: DB, have: set) -> list[str]:
    b = Binance()
    sem = asyncio.Semaphore(6)
    try:
        info = await b.http.get("/fapi/v1/exchangeInfo", limiter=b.w, weight=1)
        dead = [s["symbol"] for s in info["symbols"] if s.get("quoteAsset") == "USDT" and s["status"] != "TRADING"
                and s.get("underlyingType") == "COIN" and "_" not in s["symbol"] and s["symbol"] not in have]

        async def one(sym):
            async with sem:
                for tbl, iv, start in (("klines_1h", "1h", T0), ("klines_1d", "1d", 1_567_900_800_000)):
                    try:
                        rows = await b.klines_range(sym, iv, start, YEAR_NOW + 48 * HOUR)
                    except Exception as e:
                        print(sym, iv, e, flush=True)
                        continue
                    db.insert_rows(tbl, COLS, [(sym, *r) for r in rows if r[6] > 0])     # only while it traded
        await asyncio.gather(*(one(s) for s in dead))
        return dead
    finally:
        await b.close()


if __name__ == "__main__":
    out = Tee("r1_universe.txt")
    DEAD_DB.unlink(missing_ok=True)
    db, loc = DB(DEAD_DB), DB(LOCAL_DB)
    G.ensure_schema(db)
    dead = asyncio.run(fetch(db, {r["symbol"] for r in loc.query("SELECT DISTINCT symbol FROM klines_1h")}))
    db.insert_rows("klines_1h", COLS,
                   [tuple(r) for r in loc.query(f"SELECT {','.join(COLS)} FROM klines_1h WHERE symbol='BTCUSDT'")])
    n = db.query("SELECT COUNT(DISTINCT symbol) n FROM klines_1h WHERE symbol!='BTCUSDT' AND ts>?",
                 (YEAR_NOW - 390 * DAY,))[0]["n"]
    nd = db.query("SELECT COUNT(DISTINCT symbol) n FROM klines_1d")[0]["n"]
    out(f"closed coin perps missing from every earlier study: {len(dead)}; traded at some point in the year: {n}; "
        f"with daily history: {nd}")
    ev0 = pd.read_parquet(EVENTS)
    df, _ = G.build(db, days=390, now=YEAR_NOW)
    df = df[df.symbol != "BTCUSDT"]
    ev = pd.concat([ev0.assign(closed=False), df.assign(closed=True)], ignore_index=True)
    ev = ev.sort_values("ts").reset_index(drop=True)
    ev["base"] = (ev.r_24h >= 0.08) & (ev.r2_24h >= 0.8) & (ev.hours_with24 >= 15)
    ev.to_parquet(RD / "r1_events.parquet")
    b = ev.base
    out(f"early-grind moments: {len(ev0):,} + {len(df):,} on closed coins = {len(ev):,}; all-day base: {b.sum():,} "
        f"({(b & ev.closed).sum()} on closed coins), {b.sum() / 390:.1f} a day")
    six = {(s, int(d)) for s, t in zip(ev.symbol[b], ev.ts[b]) for d in range((t - 6 * HOUR - 1_800_000) // DAY, (t - 1) // DAY + 1)}
    wk = {(s, int(d)) for s, t in zip(ev.symbol[b], ev.ts[b]) for d in range((t - 7 * DAY) // DAY, (t + HOUR) // DAY + 1)}
    out(f"archive files needed: depth {len(six):,} coin-days, open interest {len(wk):,} coin-days (+ 40 coins for the market rule)")
