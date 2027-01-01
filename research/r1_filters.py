"""R1 part H (docs/HYPOTHESES.md): six filters on all-day grinds from data no study has used - open interest,
positioning, order-book depth and an estimated liquidation map. The trader's plan: 5x +2% / -1%, market entry, 24h.

python -m research.r1_filters archive  -> download the archive files the rules need
python -m research.r1_filters candles  -> 5-minute candles: 7 days before (the map) to 25h after each moment
python -m research.r1_filters features -> research_data/r1_features.parquet (no outcomes are read here)
python -m research.r1_filters report   -> docs/results/r1_filters.txt
"""
from __future__ import annotations

import asyncio
import sys

import numpy as np
import pandas as pd

from research.common import BAR, DAY, HOUR, LOCAL_DB, MIN, RD, YEAR_NOW, Tee, candles_db, load_paths
from research.r1_archive import AR, run as archive

from lts import grindsignal as GS
from lts import validate as V
from lts.fees import fees

LAG = 10 * MIN                                  # metrics rows must be stamped at least this long before the entry
TIERS = ((10, 0.4), (20, 0.3), (25, 0.2), (50, 0.1))
MMR, MAP_DAYS, MAP_RANGE, BAD_STEP = 0.01, 7, 0.02, 0.20
PLAN = {"leverage": 5, "target": 0.02, "stop": 0.01}
FEATS = RD / "r1_features.parquet"


def base() -> pd.DataFrame:
    e = pd.read_parquet(RD / "r1_events.parquet")
    return e[e.base][["symbol", "ts", "side", "price", "closed", "r_24h"]].reset_index(drop=True)


def market_coins() -> list[str]:
    """H5's 40 coins: most traded over the 30 days before the study begins (nothing later is used)."""
    import sqlite3
    c = sqlite3.connect(f"file:{LOCAL_DB}?mode=ro", uri=True)
    a = YEAR_NOW - 390 * DAY
    return [r[0] for r in c.execute("SELECT symbol FROM klines_1d WHERE ts>=? AND ts<? GROUP BY symbol HAVING COUNT(*)>=25 "
                                    "ORDER BY SUM(qv) DESC LIMIT 40", (a - 30 * DAY, a))]


def need():
    e = base()
    met = {(s, d) for s, t in zip(e.symbol, e.ts) for d in range(int((t - MAP_DAYS * DAY) // DAY), int((t + HOUR) // DAY) + 1)}
    dep = {(s, d) for s, t in zip(e.symbol, e.ts) for d in range(int((t - 6 * HOUR - 31 * MIN) // DAY), int((t - 1) // DAY) + 1)}
    a, b = (YEAR_NOW - 423 * DAY) // DAY, YEAR_NOW // DAY
    return met | {(s, d) for s in market_coins() for d in range(a, b + 1)}, dep


def metrics(sym):
    f = AR / f"m_{sym}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def at(ts: np.ndarray, x: np.ndarray, t: int, max_age: int = 15 * MIN):
    """Last value stamped at or before t, NaN if older than max_age."""
    i = np.searchsorted(ts, t, side="right") - 1
    return x[i] if i >= 0 and t - ts[i] <= max_age else np.nan


def fuel(t_bar, hi, lo, px, oi, vol, entry, side) -> tuple[float, float]:
    """Estimated USD of opposite-side liquidations between entry and +2% our way; and the volume placebo.
    Arrays: 5-minute bars of the last 7 days, oldest first; oi[i] = open interest (coins) at the end of bar i."""
    prev = np.r_[np.nan, oi[:-1]]
    with np.errstate(invalid="ignore", divide="ignore"):
        step = oi / prev
    step = np.where(np.isfinite(step) & (np.abs(step - 1) <= BAD_STEP), step, 1.0)
    add = np.where(step > 1, oi * (1 - 1 / step), 0.0)                        # new positions in this bar
    add = np.nan_to_num(add)
    shrink = np.minimum(step, 1.0)
    keep = np.r_[np.cumprod(shrink[::-1])[::-1][1:], 1.0]                     # what is left of them now
    later_hi = np.r_[np.fmax.accumulate(hi[::-1])[::-1][1:], -np.inf]
    later_lo = np.r_[np.fmin.accumulate(lo[::-1])[::-1][1:], np.inf]
    f = p = 0.0
    for lev, w in TIERS:
        liq = px * (1 + side * (1 / lev - MMR))                               # a long grind feeds on shorts above
        alive = (later_hi < liq) if side > 0 else (later_lo > liq)
        d = side * (liq / entry - 1)
        m = alive & (d > 0) & (d <= MAP_RANGE) & np.isfinite(liq)
        f += float((w * add * keep * liq)[m].sum())
        p += float((w * np.nan_to_num(vol) * keep * liq)[m].sum())
    return f, p


def features():
    e = base()
    mk = {}
    hours = np.arange((YEAR_NOW - 421 * DAY) // HOUR, YEAR_NOW // HOUR + 2) * HOUR
    for s in market_coins():
        m = metrics(s)
        if m is not None:
            ts, oi = m.ts.to_numpy(), m.oi.to_numpy(float)
            a = np.array([at(ts, oi, t - LAG) for t in hours])
            b = np.array([at(ts, oi, t - LAG - DAY) for t in hours])
            with np.errstate(all="ignore"):
                mk[s] = np.log(a / b)
    M = pd.DataFrame(mk, index=hours).replace([np.inf, -np.inf], np.nan)
    med = M.median(axis=1).where(M.notna().sum(axis=1) >= 20)
    gate = (med >= med.rolling(720, min_periods=480).quantile(0.20).shift(1)).where(med.notna()).astype(float)
    conn, rows = candles_db(), []
    for n, (s, g) in enumerate(e.groupby("symbol")):
        m = metrics(s)
        df = AR / f"d_{s}.parquet"
        dp = pd.read_parquet(df) if df.exists() else None
        k = pd.read_sql_query("SELECT ts,o,h,l,c,v FROM k5 WHERE symbol=? AND ts>=? AND ts<? ORDER BY ts", conn,
                              params=(s, int(g.ts.min()) - MAP_DAYS * DAY, int(g.ts.max()) + 2 * HOUR))
        kt = k.ts.to_numpy()
        ko, kh, kl, kc, kv = (k[x].to_numpy(float) for x in "ohlcv")
        if m is not None:
            mt, oi, top, crowd, taker = (m[x].to_numpy() for x in ("ts", "oi", "top", "crowd", "taker"))
        if dp is not None:
            dt = dp.ts.to_numpy()
        for r in g.itertuples():
            t, sd = int(r.ts), int(r.side)
            x = {"i": r.Index, "h5": gate.get(t, np.nan)}
            if m is not None:
                q = t - LAG
                with np.errstate(all="ignore"):
                    x["h3"] = np.log(at(mt, oi, q) / at(mt, oi, q - 6 * HOUR))
                    x["h6"] = sd * (np.log(at(mt, top, q) / at(mt, top, q - DAY)) - np.log(at(mt, crowd, q) / at(mt, crowd, q - DAY)))
                a, b = np.searchsorted(kt, [t - MAP_DAYS * DAY, t])
                if b - a >= MAP_DAYS * 288 * 0.9:
                    te = kt[a:b] + BAR
                    i = np.searchsorted(mt, te, side="right") - 1
                    oo = np.where((i >= 0) & (te - mt[np.maximum(i, 0)] <= 15 * MIN) & (te <= q), oi[np.maximum(i, 0)], np.nan)
                    if np.isfinite(oo).mean() >= 0.85:
                        oo = pd.Series(oo).ffill().to_numpy()
                        x["fuel"], x["placebo"] = fuel(kt[a:b], kh[a:b], kl[a:b], (kh + kl + kc)[a:b] / 3, oo, kv[a:b], r.price, sd)
                # H2: the first 5-minute mark of the next hour where new money arrives our way
                for j in range(1, 13):
                    u = t + j * BAR
                    o1, o0, tk = at(mt, oi, u - LAG), at(mt, oi, u - LAG - 15 * MIN), at(mt, taker, u - LAG)
                    c1, c0 = np.searchsorted(kt, [u - BAR, u - 4 * BAR])
                    if c1 >= len(kt) or kt[c1] != u - BAR or kt[c0] != u - 4 * BAR:
                        continue
                    if o1 / o0 - 1 >= 0.01 and sd * (kc[c1] / kc[c0] - 1) > 0 and ((tk > 1) if sd > 0 else (tk < 1)):
                        x["h2_ts"] = u
                        break
                x["h2_known"] = np.isfinite(at(mt, oi, t)) and np.isfinite(at(mt, oi, t + HOUR - LAG))
            if dp is not None:
                def mid(a_, b_, c_):
                    i0, i1 = np.searchsorted(dt, [a_, b_])
                    return float(np.nanmedian(dp[c_].to_numpy()[i0:i1])) if i1 - i0 >= 5 else np.nan
                ah, be = ("n_p", "n_m") if sd > 0 else ("n_m", "n_p")
                e_ = t - MIN
                x["wall2"] = mid(e_ - 10 * MIN, e_, ah + "2")
                with np.errstate(all="ignore"):
                    x["h4"] = (np.log(mid(e_ - 30 * MIN, e_, be + "1") / mid(e_ - 30 * MIN - 6 * HOUR, e_ - 6 * HOUR, be + "1"))
                               - np.log(mid(e_ - 30 * MIN, e_, ah + "1") / mid(e_ - 30 * MIN - 6 * HOUR, e_ - 6 * HOUR, ah + "1")))
            rows.append(x)
        if n % 100 == 0:
            print(n, flush=True)
    f = pd.DataFrame(rows).set_index("i").reindex(range(len(e)))
    f["h1"] = f.fuel / f.wall2
    f["h1p"] = f.placebo / f.wall2
    pd.concat([e, f], axis=1).to_parquet(FEATS)
    print(f[["h1", "h1p", "h3", "h4", "h5", "h6", "h2_ts"]].notna().mean().round(3).to_dict())


def report():
    out = Tee("r1_filters.txt")
    d = pd.read_parquet(FEATS)
    lab = GS.plan_label(PLAN)

    def outcome(ts):
        post, _ = load_paths(pd.DataFrame({"symbol": d.symbol, "ts": ts}), 289)
        return GS.plan_outcomes(post, d.side.to_numpy(), [PLAN], 24)[lab]
    d["net"] = outcome(d.ts.to_numpy())
    d["net2"] = np.where(d.h2_ts.notna(), outcome(d.h2_ts.fillna(d.ts).astype("int64").to_numpy()), np.nan)
    fee = fees()
    be = (PLAN["stop"] + fee.entry + fee.stop) / (PLAN["target"] + PLAN["stop"] + fee.stop - fee.target)
    out(f"R1 part H. All-day grinds 22 Oct 2025 - 16 Nov 2026, closed coins included: {len(d):,} moments, {d.net.notna().sum():,} "
        f"with candles. 5x +2%/-1%, break-even {be:.1%} wins.")
    out("coverage of the new data: " + ", ".join(f"{k} {d[k].notna().mean():.0%}" for k in ("h1", "h3", "h4", "h5", "h6")) +
        f", h2 {d.h2_known.fillna(False).astype(bool).mean():.0%}")

    def show(name, r, ts, side=None, tail=""):
        r, ts = np.asarray(r, float) / PLAN["stop"], np.asarray(ts)
        ok = np.isfinite(r)
        if ok.sum() < 20:
            out(f"  {name:<34} n {ok.sum()}")
            return None
        st, b = V.stats(r[ok], ts[ok]), V.both_t(r[ok], ts[ok])
        out(f"  {name:<34} n {st['n']:>5} ({st['per_day']:4.1f}/day) won {st['win']:.1%} net {st['mean'] * PLAN['stop']:+.3%} "
            f"t day {st['t_day']:+.2f} / trade {b['t_trade']:+.2f} months+ {st['months_pos']:.0%} w/o best 5 days "
            f"{b['mean_wo_best'] * PLAN['stop']:+.3%}{tail}")
        return st | b
    ts = d.ts.to_numpy()
    show("base: every all-day grind", d.net, ts)
    show("  closed coins only", d.net[d.closed], ts[d.closed])
    h = (ts < np.median(ts))
    rules = {"H1 fuel >= 0.5 of the wall": ("h1", d.h1 >= 0.5), "H2 new money in the next hour": ("h2", d.h2_ts.notna()),
             "H3 open interest up over 6h": ("h3", d.h3 >= 0), "H4 book refills behind": ("h4", d.h4 >= 0.3),
             "H5 market not deleveraging": ("h5", d.h5 == 1), "H6 top traders vs crowd": ("h6", d.h6 >= 0.10)}
    res = {}
    out("\nRULES (taken, then the moments each rule skipped where its data exists)")
    for name, (col, m) in rules.items():
        m = m.to_numpy(bool)
        if col == "h2":
            res[name] = show(name, d.net2[m], d.h2_ts[m].astype("int64"))
            show("    same moments, at the hour close", d.net[m], ts[m])
            known = d.h2_known.fillna(False).astype(bool).to_numpy()
        else:
            res[name] = show(name, d.net[m], ts[m])
            known = d[col].notna().to_numpy()
        show("    skipped", d.net[known & ~m], ts[known & ~m])
        for a, mm in (("first half", h), ("second half", ~h), ("long", d.side.to_numpy() > 0), ("short", d.side.to_numpy() < 0)):
            src = d.net2 if col == "h2" else d.net
            show(f"    {a}", src[m & mm], ts[m & mm])
    k = int((d.h1 >= 0.5).sum())
    if k >= 20:
        show(f"placebo P1 (volume map, top {k})", d.net[d.h1p >= d.h1p.nlargest(k).min()], ts[d.h1p >= d.h1p.nlargest(k).min()])
    names = [n for n in res if res[n]]
    tc = {f: dict(zip(names, V.holm([res[n][f] for n in names]))) for f in ("t_day", "t_trade")}
    out("\nPASS BAR (both t's >= 3 after Holm over 6, >= +0.10R, >= 60% months, positive without the best 5 days)")
    for n in rules:
        if not res.get(n):
            out(f"  {n}: untestable")
            continue
        ok, why = V.passes_discovery(res[n], min(tc["t_day"][n], tc["t_trade"][n]))
        if not res[n]["mean_wo_best"] > 0:
            ok, why = False, why + ["loses without its best 5 days"]
        out(f"  {n}: {'PASSED' if ok else 'not passed: ' + '; '.join(why)}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "archive":
        met, dep = need()
        asyncio.run(archive("metrics", met, 32))
        asyncio.run(archive("bookDepth", dep, 16))
    elif cmd == "candles":
        from research.fetch_candles import run as fetch
        e = base()
        asyncio.run(fetch([(s, int(t) - MAP_DAYS * DAY, int(t) + 26 * HOUR) for s, t in zip(e.symbol, e.ts)], "5m"))
    else:
        {"features": features, "report": report}[cmd]()
