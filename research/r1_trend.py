"""R1 part T (docs/HYPOTHESES.md): multi-day trend on the 30 most traded coins, 2020-2026, closed coins included.

python -m research.r1_trend data    -> daily candles of every coin perp to 1 Jan 2027 (research_data/trend.sqlite)
python -m research.r1_trend funding -> settled funding for every coin the rules ever pick
python -m research.r1_trend report  -> docs/results/r1_trend.txt (confirmation only for rules that were frozen)
"""
from __future__ import annotations

import asyncio
import sqlite3
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from research.common import DAY, HOUR, RD, RESULTS, Tee

from lts import validate as V
from lts.config import load_config
from lts.fees import fees

DBP = RD / "trend.sqlite"
ms = lambda y, m, d: int(datetime(y, m, d, tzinfo=timezone.utc).timestamp() * 1000)
T0, CONF, T1 = ms(2020, 1, 1), ms(2025, 7, 1), ms(2027, 1, 1)
TOP, LOOK, HOLD, STEP, ATR_N, ATR_X = 30, 28, 5, 5, 14, 2.0
F = fees()


def db():
    c = sqlite3.connect(DBP)
    c.executescript("""CREATE TABLE IF NOT EXISTS d1 (symbol TEXT, ts INTEGER, o REAL, h REAL, l REAL, c REAL, qv REAL,
                       PRIMARY KEY (symbol, ts)) WITHOUT ROWID;
                       CREATE TABLE IF NOT EXISTS fund (symbol TEXT, ts INTEGER, rate REAL, PRIMARY KEY (symbol, ts)) WITHOUT ROWID;
                       CREATE TABLE IF NOT EXISTS fund_done (symbol TEXT PRIMARY KEY, n INTEGER);""")
    return c


async def data():
    from lts.exchanges import Binance
    b, c, sem, bad = Binance(), db(), asyncio.Semaphore(6), []
    try:
        info = await b.http.get("/fapi/v1/exchangeInfo", limiter=b.w, weight=1)
        syms = [s["symbol"] for s in info["symbols"] if s.get("quoteAsset") == "USDT" and "_" not in s["symbol"]
                and s.get("underlyingType") == "COIN" and s["symbol"] not in load_config().universe.exclude]

        async def one(s):
            async with sem:
                try:
                    rows = await b.klines_range(s, "1d", ms(2019, 9, 1), T1 + DAY)
                except Exception as e:
                    bad.append((s, str(e)[:60]))
                    return
                c.executemany("INSERT OR REPLACE INTO d1 VALUES (?,?,?,?,?,?,?)",
                              [(s, r[0], r[1], r[2], r[3], r[4], r[6]) for r in rows if r[6] > 0])
        await asyncio.gather(*(one(s) for s in syms))
        c.commit()
        print(len(syms), "coin perps asked,", c.execute("SELECT COUNT(DISTINCT symbol), COUNT(*) FROM d1").fetchone(), "failed", bad)
    finally:
        await b.close()


def panel():
    d = pd.read_sql_query("SELECT * FROM d1", db())
    idx = np.arange(d.ts.min(), T1 + 2 * DAY, DAY)
    return {k: d.pivot(index="ts", columns="symbol", values=k).reindex(idx) for k in ("o", "h", "l", "c", "qv")}


def trades(P: dict, offset: int = 0) -> pd.DataFrame:
    """Every position of both rules. All inputs to a decision at day i's open end with day i-1."""
    o, h, l, c, qv = (P[k] for k in ("o", "h", "l", "c", "qv"))
    idx, names = o.index.to_numpy(), o.columns.to_numpy()
    O, H, L, C = (x.to_numpy() for x in (o, h, l, c))
    liq = qv.rolling(30, min_periods=30).median().shift(1).to_numpy()
    age = c.notna().cumsum().shift(1).to_numpy()
    r28 = (c.shift(1) / c.shift(1 + LOOK) - 1).to_numpy()
    pc = c.shift(1)
    tr = np.maximum(h - l, np.maximum((h - pc).abs(), (l - pc).abs()))
    atr = (tr.rolling(ATR_N, min_periods=ATR_N).mean().shift(1) / c.shift(1)).to_numpy()
    btc = r28[:, list(names).index("BTCUSDT")]
    rows = []
    first = int(np.searchsorted(idx, T0)) + offset
    for i in range(first, len(idx), STEP):
        if idx[i] + HOLD * DAY > T1 or i + HOLD >= len(idx):
            break
        ok = np.isfinite(O[i]) & np.isfinite(liq[i]) & (age[i] >= 60) & np.isfinite(r28[i]) & (atr[i] > 0)
        cand = np.flatnonzero(ok)
        for j in cand[np.argsort(-liq[i][cand])][:TOP]:
            e, stop = O[i, j], ATR_X * atr[i, j]
            for side in (1, -1):
                out_, day = None, HOLD
                for k in range(HOLD):
                    if not np.isfinite(O[i + k, j]):                       # the coin stopped trading: last price
                        out_, day = side * (C[i + k - 1, j] / e - 1), k
                        break
                    op = side * (O[i + k, j] / e - 1)
                    if op <= -stop:                                       # opened beyond the stop
                        out_, day = op, k
                        break
                    worst = side * ((L if side > 0 else H)[i + k, j] / e - 1)
                    if worst <= -stop:
                        out_, day = -stop, k + 1
                        break
                if out_ is None:
                    x = O[i + HOLD, j] if np.isfinite(O[i + HOLD, j]) else C[i + HOLD - 1, j]
                    out_ = side * (x / e - 1)
                rows.append((names[j], int(idx[i]), side, r28[i, j], btc[i], stop, out_, day))
    d = pd.DataFrame(rows, columns=["symbol", "ts", "side", "r28", "btc28", "stop", "gross", "days"])
    d["T1"] = d.side == np.where(d.r28 > 0, 1, -1)
    d["T2"] = (d.side > 0) & (d.r28 > 0) & (d.btc28 > 0)
    return d


async def funding():
    from lts.exchanges import Binance
    P = panel()
    syms = sorted(set().union(*(set(trades(P, k).symbol) for k in range(STEP))))
    b, c = Binance(), db()
    done = {r[0] for r in c.execute("SELECT symbol FROM fund_done")}
    try:
        for n, s in enumerate([x for x in syms if x not in done]):
            t, got = T0, 0
            while t < T1:
                try:
                    rows = await b.funding_hist(s, start=t, limit=1000)
                except Exception as e:
                    print(s, str(e)[:60], flush=True)
                    break
                c.executemany("INSERT OR REPLACE INTO fund VALUES (?,?,?)", [(s, *r) for r in rows])
                got += len(rows)
                if len(rows) < 1000:
                    break
                t = rows[-1][0] + 1
            c.execute("INSERT OR REPLACE INTO fund_done VALUES (?,?)", (s, got))
            c.commit()
            if n % 50 == 0:
                print(n, len(syms), flush=True)
        print("funding for", len(syms), "coins,", c.execute("SELECT COUNT(*) FROM fund").fetchone())
    finally:
        await b.close()


def add_costs(d: pd.DataFrame) -> pd.DataFrame:
    fz = {s: (g.ts.to_numpy(), np.r_[0, np.cumsum(g.rate.to_numpy())])
          for s, g in pd.read_sql_query("SELECT * FROM fund ORDER BY symbol, ts", db()).groupby("symbol")}
    fd = np.zeros(len(d))
    known = np.zeros(len(d), bool)
    for i, (s, t, sd, k) in enumerate(zip(d.symbol, d.ts, d.side, d.days)):
        if s in fz:
            ts, cs = fz[s]
            a, b = np.searchsorted(ts, [t + HOUR, t + max(k, 1) * DAY + HOUR])      # not the payment at the entry itself
            fd[i], known[i] = sd * (cs[b] - cs[a]), b > a
    d = d.assign(fund=fd, fund_known=known)
    d["net"] = d.gross - F.entry - F.stop - d.fund
    d["r"] = d.net / d.stop
    return d


def line(g: pd.DataFrame) -> str:
    if len(g) < 5:
        return f"n {len(g)}"
    st, b = V.stats(g.r.to_numpy(), g.ts.to_numpy()), V.both_t(g.r.to_numpy(), g.ts.to_numpy())
    return (f"n {st['n']:>5} ({st['days']:>3} dates) won {st['win']:.1%} net {g.net.mean():+.2%} = {st['mean']:+.3f}R  "
            f"t day {st['t_day']:+.2f} / trade {b['t_trade']:+.2f}  months+ {st['months_pos']:.0%}  w/o best 5 dates {b['mean_wo_best']:+.3f}R")


def report():
    out = Tee("r1_trend.txt")
    P = panel()
    d = add_costs(trades(P))
    out(f"R1 part T: top {TOP} coins by 30-day median volume, entries every {STEP} days, {LOOK}-day trend, {HOLD}-day hold, stop "
        f"{ATR_X:g} x ATR{ATR_N}. {P['c'].shape[1]} coins incl. closed ones; funding known for {d.fund_known.mean():.1%} of positions; "
        f"median stop {d['stop'].median():.1%}")
    dev = d.ts < CONF
    fam = {k: V.stats(d.r[d[k] & dev].to_numpy(), d.ts[d[k] & dev].to_numpy()) for k in ("T1", "T2")}
    bt = {k: V.both_t(d.r[d[k] & dev].to_numpy(), d.ts[d[k] & dev].to_numpy()) for k in fam}
    tc = {n: dict(zip(fam, V.holm([x[k][f] for k in fam]))) for n, x, f in (("day", fam, "t_day"), ("trade", bt, "t_trade"))}
    passed = []
    out("\nDEVELOPMENT 2020 - Jun 2025")
    for k in fam:
        ok, why = V.passes_discovery(fam[k], min(tc["day"][k], tc["trade"][k]))
        if not bt[k]["mean_wo_best"] > 0:
            ok, why = False, why + ["not positive without its best 5 dates"]
        out(f"  {k}: {line(d[d[k] & dev])}\n      {'PASSED' if ok else 'not passed: ' + '; '.join(why)}")
        passed += [k] * ok
        for lab, m in (("long", d.side > 0), ("short", d.side < 0)):
            if (d[k] & dev & m).any():
                out(f"      {lab:<6}{line(d[d[k] & dev & m])}")
        yr = pd.to_datetime(d.ts, unit="ms").dt.year
        for y in sorted(yr[dev].unique()):
            out(f"      {y}  {line(d[d[k] & dev & (yr == y)])}")
    out(f"  always long the same coins: {line(d[dev & (d.side > 0)])}")
    for off in range(1, STEP):
        x = add_costs(trades(P, off))
        x = x[x.ts < CONF]
        out(f"  starting {off} day(s) later: T1 {line(x[x.T1])}\n{'':>27}T2 {line(x[x.T2])}")
    if not passed:
        out("\nNo rule passed development; the confirmation period stays locked.")
        return
    sp = V.Split("r1_trend", CONF, RESULTS)
    sp.freeze({k: {"top": TOP, "look": LOOK, "hold": HOLD, "step": STEP, "atr": [ATR_N, ATR_X]} for k in passed})
    out("\nCONFIRMATION Jul 2025 - Dec 2026 (frozen rules only)")
    for k in passed:
        m = d[k] & sp.confirmation(d.ts.to_numpy(), k)
        g = d[m]
        st, b = V.stats(g.r.to_numpy(), g.ts.to_numpy()), V.both_t(g.r.to_numpy(), g.ts.to_numpy())
        ok = V.passes_confirmation(st) and b["t_trade"] >= 2 and b["mean_wo_best"] > 0
        out(f"  {k}: {line(g)}  -> {'CONFIRMED' if ok else 'NOT confirmed'}")


if __name__ == "__main__":
    f = {"data": data, "funding": funding, "report": report}[sys.argv[1]]
    asyncio.run(f()) if asyncio.iscoroutinefunction(f) else f()
