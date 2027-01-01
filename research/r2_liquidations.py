"""R2 (docs/HYPOTHESES.md): the server's own liquidation prints and order-book snapshots, 17 Nov - 31 Dec 2026.

python -m research.r2_liquidations rules -> docs/results/r2_liquidations.txt
python -m research.r2_liquidations map   -> docs/results/r2_map_check.txt (is the estimated heat map right?)
"""
from __future__ import annotations

import asyncio
import sys

import numpy as np
import pandas as pd

from research.common import BAR, DAY, HOUR, MIN, RD, Tee, candles_db, load_paths
from research.r1_filters import LAG, MAP_DAYS, PLAN, fuel

from lts import grindsignal as GS
from lts import validate as V

SRV = RD / "server"
W15 = 15 * MIN


def liqs() -> pd.DataFrame:
    d = pd.read_parquet(SRV / "liquidations.parquet")
    return d[d.symbol.str.endswith("USDT")].sort_values("ts").reset_index(drop=True)


def rules():
    out = Tee("r2_liquidations.txt")
    L = liqs()
    t0, t1 = int(L.ts.min()), int(L.ts.max())
    ev = pd.read_parquet(RD / "forward_events.parquet")[["symbol", "ts", "side"]].reset_index(drop=True)
    out(f"R2: {len(L):,} USDT liquidations, {L.symbol.nunique()} coins, ${L.usd.sum() / 1e9:.1f}B; {len(ev):,} early grinds 17 Nov - 31 Dec")
    # whole market: last hour, every 5 minutes, against the trailing 7 days
    g = np.arange(t0 // BAR + 1, t1 // BAR + 1) * BAR
    per = {s: np.bincount(((x.ts.to_numpy() - (g[0] - BAR)) // BAR).clip(0, len(g) - 1), x.usd.to_numpy(), len(g))
           for s, x in L.groupby("side")}                        # bin i ends at g[i]
    h = {s: pd.Series(v).rolling(12).sum() for s, v in per.items()}
    tot = h["long_liq"] + h["short_liq"]
    big = tot >= tot.rolling(7 * 288, min_periods=2 * 288).quantile(0.95).shift(1)
    shorts = (h["short_liq"] / tot).to_numpy()
    big, known_m = big.to_numpy(), (tot.rolling(7 * 288, min_periods=2 * 288).count().shift(1) >= 2 * 288).to_numpy()
    B = pd.read_parquet(SRV / "book_snapshots.parquet", columns=["symbol", "ts", "bid1", "ask1"]).sort_values("ts")
    books = {s: x for s, x in B.groupby("symbol")}
    by = {s: x for s, x in L.groupby("symbol")}
    rows = []
    for s, e in ev.groupby("symbol"):
        x, b = by.get(s), books.get(s)
        if x is not None:
            lt, usd, sh = x.ts.to_numpy(), x.usd.to_numpy(), (x.side == "short_liq").to_numpy()
        for r in e.itertuples():
            t, sd = int(r.ts), int(r.side)
            o = {"i": r.Index, "k12": t - t0 >= DAY}
            if x is not None and o["k12"]:
                a, z = np.searchsorted(lt, [max(t - 7 * DAY, t0), t])
                n = int((min(7 * DAY, t - t0)) // W15)
                q = np.bincount(((t - 1 - lt[a:z]) // W15).clip(0, n - 1), usd[a:z], n)      # bin 0 = the last 15 minutes
                floor = max(5 * float(np.median(q[1:])), 10_000.0)
                i0 = np.searchsorted(lt, t - W15)
                su, lu = usd[i0:z][sh[i0:z]].sum(), usd[i0:z][~sh[i0:z]].sum()
                opp, own = (su, lu) if sd > 0 else (lu, su)
                o["l1"] = opp >= floor and opp >= 0.7 * (opp + own)
                o["l2"] = own >= floor and own >= 0.7 * (opp + own)
            elif o["k12"]:
                o["l1"] = o["l2"] = False
            j = (t - g[0]) // BAR
            if 0 <= j < len(g) and known_m[j]:
                o["l3"] = bool(big[j] and ((shorts[j] >= 0.7) if sd > 0 else (shorts[j] <= 0.3)))
            if b is not None:
                j = np.searchsorted(b.ts.to_numpy(), t, side="right") - 1
                if j >= 0 and t - b.ts.iat[j] <= 10 * MIN:
                    be, ah = (b.bid1.iat[j], b.ask1.iat[j]) if sd > 0 else (b.ask1.iat[j], b.bid1.iat[j])
                    o["l4"] = bool(ah > 0 and be >= 1.5 * ah)
            rows.append(o)
    f = pd.DataFrame(rows).set_index("i").reindex(range(len(ev)))
    post, _ = load_paths(ev, 289)
    net = GS.plan_outcomes(post, ev.side.to_numpy(), [PLAN], 24)[GS.plan_label(PLAN)]
    ts, side = ev.ts.to_numpy(), ev.side.to_numpy()

    def show(name, m):
        m = np.asarray(m, bool) & np.isfinite(net)
        if m.sum() < 10:
            out(f"  {name:<44} n {m.sum()}")
            return None
        r = net[m] / PLAN["stop"]
        st, b = V.stats(r, ts[m]), V.both_t(r, ts[m])
        out(f"  {name:<44} n {st['n']:>5} ({st['days']:>2} days) won {st['win']:.1%} net {net[m].mean():+.3%} t day {st['t_day']:+.2f} / "
            f"trade {b['t_trade']:+.2f} w/o best 5 days {b['mean_wo_best'] * PLAN['stop']:+.3%}")
        return st | b
    show("every early grind", np.ones(len(ev), bool))
    res = {}
    for k, name in (("l1", "L1 other side being liquidated"), ("l2", "L2 own side just flushed"),
                    ("l3", "L3 market cascade our way"), ("l4", "L4 book protects the stop side")):
        c = f[k] if k in f else pd.Series(np.nan, index=f.index)
        m, kn = c.eq(True).to_numpy(), c.notna().to_numpy()
        res[name] = show(name, m)
        show("    skipped", kn & ~m)
        show("    longs", m & (side > 0))
        show("    shorts", m & (side < 0))
    names = [n for n in res if res[n]]
    tc = {q: dict(zip(names, V.holm([res[n][q] for n in names]))) for q in ("t_day", "t_trade")}
    out("\nPASS BAR (development only; 45 days; Holm over 4)")
    # the registered bar needs 60 days and the recording has 45, so nothing can pass yet: the other reasons are what counts
    for n in res:
        if not res[n]:
            out(f"  {n}: untestable")
            continue
        ok, why = V.passes_discovery(res[n], min(tc["t_day"][n], tc["t_trade"][n]))
        if not res[n]["mean_wo_best"] > 0:
            ok, why = False, why + ["loses without its best 5 days"]
        out(f"  {n}: {'PASSED' if ok else 'not passed: ' + '; '.join(why)}")


def map_check():
    from research.r1_archive import AR, run as archive
    from research.fetch_candles import run as fetch
    out = Tee("r2_map_check.txt")
    L = liqs()
    coins = list(L.groupby("symbol").usd.sum().nlargest(30).index)
    a, z = int(L.ts.min()) // HOUR * HOUR + HOUR, int(pd.Timestamp("2026-12-31", tz="UTC").timestamp() * 1000)
    asyncio.run(archive("metrics", {(s, d) for s in coins for d in range((a - MAP_DAYS * DAY) // DAY, z // DAY + 1)}, 32))
    asyncio.run(fetch([(s, a - MAP_DAYS * DAY, z + 5 * HOUR) for s in coins], "5m"))
    conn, rows = candles_db(), []
    for s in coins:
        fm = AR / f"m_{s}.parquet"
        if not fm.exists():
            continue
        m = pd.read_parquet(fm)
        mt, oi = m.ts.to_numpy(), m.oi.to_numpy(float)
        k = pd.read_sql_query("SELECT ts,h,l,c,v FROM k5 WHERE symbol=? AND ts>=? AND ts<? ORDER BY ts", conn,
                              params=(s, a - MAP_DAYS * DAY, z + 5 * HOUR))
        kt, kh, kl, kc, kv = (k[x].to_numpy() for x in ("ts", "h", "l", "c", "v"))
        x = L[L.symbol == s]
        lt, usd, sh = x.ts.to_numpy(), x.usd.to_numpy(), (x.side == "short_liq").to_numpy()
        for t in range(a, z, 4 * HOUR):                          # windows do not overlap
            i0, i1, i2 = np.searchsorted(kt, [t - MAP_DAYS * DAY, t, t + 4 * HOUR])
            if i1 - i0 < MAP_DAYS * 288 * 0.9 or i2 - i1 < 46:
                continue
            te = kt[i0:i1] + BAR
            i = np.searchsorted(mt, te, side="right") - 1
            oo = np.where((i >= 0) & (te - mt[np.maximum(i, 0)] <= 15 * MIN) & (te <= t - LAG), oi[np.maximum(i, 0)], np.nan)
            if np.isfinite(oo).mean() < 0.85:
                continue
            oo, e = pd.Series(oo).ffill().to_numpy(), kc[i1 - 1]
            px = (kh + kl + kc)[i0:i1] / 3
            (fu, pu), (fd, pd_) = (fuel(kt[i0:i1], kh[i0:i1], kl[i0:i1], px, oo, kv[i0:i1], e, sd) for sd in (1, -1))
            H, Lo = kh[i1:i2], kl[i1:i2]
            up, dn = H.max() / e - 1, 1 - Lo.min() / e
            hu, hd = np.flatnonzero(H >= e * 1.01), np.flatnonzero(Lo <= e * 0.99)
            first = 0 if not len(hu) and not len(hd) else (1 if (hu[0] if len(hu) else 999) < (hd[0] if len(hd) else 999) else
                                                          (-1 if (hd[0] if len(hd) else 999) < (hu[0] if len(hu) else 999) else 0))
            j0, j1 = np.searchsorted(lt, [t, t + 4 * HOUR])
            rows.append((s, t, fu, fd, pu, pd_, first, up, dn, usd[j0:j1][sh[j0:j1]].sum(), usd[j0:j1][~sh[j0:j1]].sum()))
    d = pd.DataFrame(rows, columns=["symbol", "ts", "fu", "fd", "pu", "pd", "first", "up", "dn", "short_usd", "long_usd"])
    out(f"Estimated liquidation map against {len(L):,} recorded liquidations: {d.symbol.nunique()} coins, {len(d):,} separate 4-hour windows")
    for lab, u, w in (("liquidation map (open interest)", "fu", "fd"), ("placebo (volume instead)", "pu", "pd")):
        out(f"\n{lab}")
        for name, k in (("any difference", 1.0), ("one side 2x heavier", 2.0), ("one side 5x heavier", 5.0)):
            hi, lo = d[[u, w]].max(axis=1), d[[u, w]].min(axis=1)
            q = d[(hi > 0) & (hi >= k * lo) & (hi > lo)]
            side = np.where(q[u] > q[w], 1, -1)
            mv = q["first"] != 0
            win = (q["first"] == side)[mv].astype(float).to_numpy()
            b = V.both_t(win - 0.5, q.ts[mv].to_numpy())
            heavy = np.where(side > 0, q.short_usd, q.long_usd) / np.where(side > 0, q.up, q.dn).clip(0.002)
            light = np.where(side > 0, q.long_usd, q.short_usd) / np.where(side > 0, q.dn, q.up).clip(0.002)
            lr = np.log((heavy + 1) / (light + 1))
            bl = V.both_t(lr, q.ts.to_numpy())
            out(f"  {name:<22} windows {len(q):>5}; 1% move reached first on the heavier side {win.mean():.1%} of {mv.sum()} "
                f"(50% = no pull, t {b['t_trade']:+.1f}); real liquidations per 1% travelled, heavier/lighter side: median ratio "
                f"{np.exp(np.median(lr)):.2f} (t {bl['t_trade']:+.1f})")


if __name__ == "__main__":
    {"rules": rules, "map": map_check}[sys.argv[1]]()
