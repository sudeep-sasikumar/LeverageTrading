"""P2 (docs/HYPOTHESES.md): the frozen steady rule on 17 Nov - 31 Dec 2026, which no study has looked at.

python -m research.p2_forward data     -> refresh a COPY of the local database to 1 Jan 2027
python -m research.p2_forward events   -> early-grind moments of the window
python -m research.p2_forward report   -> docs/results/p2_forward.txt (fetches the 5m candles it needs)
"""
from __future__ import annotations

import asyncio
import sqlite3
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from research.common import BAR, DAY, HOUR, LOCAL_DB, RD, Tee, load_paths, r3_mask

from lts import grindsignal as GS
from lts import validate as V
from lts.config import load_config
from lts.db import DB

FWD_DB, FWD_EVENTS = RD / "forward.sqlite", RD / "forward_events.parquet"
T0 = int(datetime(2026, 11, 17, tzinfo=timezone.utc).timestamp() * 1000)
T1 = int(datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def data():
    from lts.exchanges import Binance, Weex
    from lts.grindlab_data import refresh
    from lts.universe import refresh_universe
    if not FWD_DB.exists():
        src, dst = sqlite3.connect(f"file:{LOCAL_DB}?mode=ro", uri=True), sqlite3.connect(FWD_DB)
        for t in ("klines_1h", "klines_1d", "funding", "symbols", "symbol_tags", "announcements", "kv"):
            dst.execute(src.execute("SELECT sql FROM sqlite_master WHERE name=?", (t,)).fetchone()[0])
            n = len(src.execute(f"PRAGMA table_info({t})").fetchall())
            dst.executemany(f"INSERT INTO {t} VALUES ({','.join('?' * n)})", src.execute(f"SELECT * FROM {t}"))
        dst.commit()
        dst.close()
    db = DB(FWD_DB)

    async def uni():
        b, w = Binance(), Weex()
        try:
            return await refresh_universe(load_config(), db, b, w)
        finally:
            await b.close()
            await w.close()
    print("active symbols", asyncio.run(uni()), flush=True)
    print(asyncio.run(refresh(db, hourly_days=90, funding_days=90, announcements=False)), flush=True)
    print("hourly candles to", pd.to_datetime(db.query("SELECT MAX(ts) t FROM klines_1h")[0]["t"], unit="ms"))


def events():
    from lts import grindlab as G
    df, _ = G.build(DB(FWD_DB), days=(T1 - T0) / DAY, now=T1)
    df = df[(df.ts >= T0) & (df.ts + 24 * HOUR <= T1)].reset_index(drop=True)
    df.to_parquet(FWD_EVENTS)
    print(f"{len(df):,} early-grind moments, {r3_mask(df).sum()} meeting the steady rule")


def report():
    from research.fetch_candles import run as fetch
    out = Tee("p2_forward.txt")
    ev = pd.read_parquet(FWD_EVENTS)
    asyncio.run(fetch([(s, int(t), int(t) + 24 * HOUR + BAR) for s, t in zip(ev.symbol, ev.ts)], "5m"))
    gs = load_config().grindsignal
    post, _ = load_paths(ev[["symbol", "ts"]], 289)
    res = GS.plan_outcomes(post, ev.side.to_numpy(), gs.plans, gs.hours)
    r3, ts, side = r3_mask(ev), ev.ts.to_numpy(), ev.side.to_numpy()
    out(f"P2 forward test, entries {pd.to_datetime(ts.min(), unit='ms'):%d %b %Y} - {pd.to_datetime(ts.max(), unit='ms'):%d %b %Y}"
        f" (rules frozen 25 Nov 2026; window unseen until this run)")
    for pl in gs.plans:
        net = res[GS.plan_label(pl)]
        out(f"\n{GS.plan_name(pl)}")
        for lab, m in (("all early grinds", np.ones(len(ev), bool)), ("steady rule", r3), ("steady, longs", r3 & (side > 0)),
                       ("steady, shorts", r3 & (side < 0))):
            st = V.stats(net[m], ts[m])
            if st.get("n"):
                out(f"  {lab:<18} n {st['n']:>5} ({st['per_day']:.1f}/day, {st['days']} days) won {st['win']:.1%} "
                    f"net {st['mean']:+.3%} t {st['t_day']:+.2f}")


if __name__ == "__main__":
    {"data": data, "events": events, "report": report}[sys.argv[1]]()
