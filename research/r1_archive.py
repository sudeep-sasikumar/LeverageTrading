"""R1: Binance public archive files (data.binance.vision) -> compact per-coin arrays in research_data/archive/.

metrics   -> m_<SYMBOL>.parquet  ts, oi, top (top-trader position ratio), crowd (global account ratio), taker
bookDepth -> d_<SYMBOL>.parquet  ts, n_m2, n_m1, n_p1, n_p2 (cumulative notional within 1% / 2% below / above mid)
Each zip is checked against its published SHA-256, parsed, and not kept. Resumable: finished coin-days are listed in
archive/done_<kind>.txt (absent files too). Archive rows can be out of order: they are sorted and de-duplicated.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import time
import zipfile

import aiohttp
import pandas as pd

from research.common import DAY, RD

AR = RD / "archive"
AR.mkdir(exist_ok=True)
URL = "https://data.binance.vision/data/futures/um/daily/{k}/{s}/{s}-{k}-{d}.zip"


def parse(kind: str, raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
    if kind == "metrics":
        out = pd.DataFrame({"ts": pd.to_datetime(df.create_time).to_numpy("datetime64[ms]").astype("int64"),
                            "oi": df.sum_open_interest, "top": df.sum_toptrader_long_short_ratio,
                            "crowd": df.count_long_short_ratio, "taker": df.sum_taker_long_short_vol_ratio})
    else:
        df = df[df.percentage.isin([-2, -1, 1, 2])]
        p = df.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
        out = pd.DataFrame({"ts": pd.to_datetime(p.index).to_numpy("datetime64[ms]").astype("int64")})
        for c, n in ((-2, "n_m2"), (-1, "n_m1"), (1, "n_p1"), (2, "n_p2")):
            out[n] = p[c].to_numpy() if c in p else float("nan")
    return out.sort_values("ts").drop_duplicates("ts", keep="first")


async def run(kind: str, days: set[tuple[str, int]], workers: int = 24) -> None:
    """days: (symbol, UTC day number)."""
    donef = AR / f"done_{kind}.txt"
    done = {tuple(x.split()[:2]) for x in donef.read_text().splitlines()} if donef.exists() else set()
    by: dict[str, list[int]] = {}
    for s, d in days:
        if (s, str(d)) not in done:
            by.setdefault(s, []).append(d)
    total = sum(map(len, by.values()))
    print(f"{kind}: {total:,} files to fetch ({len(days) - total:,} already done)", flush=True)
    sem, t0, n, absent = asyncio.Semaphore(workers), time.time(), 0, 0

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as http:
        async def get(url):
            for a in range(6):
                try:
                    async with http.get(url) as r:
                        if r.status == 404:
                            return None
                        r.raise_for_status()
                        return await r.read()
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    await asyncio.sleep(2 * (a + 1))
            raise SystemExit(f"gave up on {url}")

        async def one(sym, d):
            nonlocal n, absent
            async with sem:
                u = URL.format(k=kind, s=sym, d=time.strftime("%Y-%m-%d", time.gmtime(d * DAY / 1000)))
                raw = await get(u)
                if raw is not None:
                    want = (await get(u + ".CHECKSUM") or b"").split()[:1]
                    if want and hashlib.sha256(raw).hexdigest().encode() != want[0]:
                        raise SystemExit(f"checksum mismatch: {u}")
                    res = await asyncio.to_thread(parse, kind, raw)
                else:
                    res, absent = None, absent + 1
            n += 1
            if n % 4000 == 0:
                print(f"  {n:,}/{total:,} {(time.time() - t0) / 60:.0f} min, {absent} absent", flush=True)
            return d, res

        async def coin(sym, ds):
            got = await asyncio.gather(*(one(sym, d) for d in ds))
            parts = [r for _, r in got if r is not None and len(r)]
            f = AR / f"{kind[0] if kind == 'metrics' else 'd'}_{sym}.parquet"
            if parts:
                old = [pd.read_parquet(f)] if f.exists() else []
                pd.concat(old + parts).sort_values("ts").drop_duplicates("ts").to_parquet(f, index=False)
            with open(donef, "a") as fh:
                fh.writelines(f"{sym} {d} {'absent' if r is None else len(r)}\n" for d, r in got)
        items = sorted(by.items())
        for i in range(0, len(items), 12):
            await asyncio.gather(*(coin(s, ds) for s, ds in items[i:i + 12]))
    print(f"{kind}: done, {n:,} files in {(time.time() - t0) / 60:.0f} min, {absent} absent", flush=True)
