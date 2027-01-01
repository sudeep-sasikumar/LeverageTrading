"""Does the live veto (lts/liqstate.py) give the same answers as the R2 study on the server's real recordings?
Run: python -m research.r2_parity -> docs/results/r2_parity.txt"""
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research import r2_liquidations as R

from lts import liqstate
from lts.db import DB
from lts.microstructure import ensure_schema

frames, _re, tee = {}, pd.DataFrame.reindex, R.Tee


def keep(self, *a, **k):
    o = _re(self, *a, **k)
    if "l1" in o.columns and "l3" in o.columns:
        frames["f"] = o
    return o


R.Tee = lambda *_: (lambda *a: None)
R.GS.plan_outcomes = lambda post, side, plans, hours: {R.GS.plan_label(plans[0]): np.full(len(side), np.nan)}
R.load_paths = lambda ev, n: (np.zeros((1, 1, 4)), None)          # outcomes are not needed here
pd.DataFrame.reindex = keep
R.rules()
pd.DataFrame.reindex = _re
f, ev = frames["f"], pd.read_parquet(R.RD / "forward_events.parquet")
out = tee("r2_parity.txt")
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    db = DB(Path(tmp) / "p.sqlite")
    ensure_schema(db)
    L = pd.read_parquet(R.SRV / "liquidations.parquet")            # every row, the mis-sized ones too, as on the server
    db.conn.executemany("INSERT INTO liquidations VALUES (?,?,?,?,?,?)", L[["symbol", "ts", "side", "price", "qty", "usd"]].itertuples(index=False))
    db.conn.commit()
    start = int(R.liqs().ts.min())
    hit = np.flatnonzero((f.l1.eq(True) | f.l2.eq(True) | f.l3.eq(True)).to_numpy())
    rng = np.random.default_rng(3)
    pick = np.r_[rng.choice(hit, min(200, len(hit)), replace=False), rng.choice(len(f), 200, replace=False)]
    same = n = implied = nl3 = 0
    t0 = time.time()
    for i in pick:
        r, ts = f.iloc[i], int(ev.ts.iat[i])
        c, m = liqstate.coin_burst(db, ev.symbol.iat[i], ts, start), liqstate.market_burst(db, ts, start)
        if r.k12 == True and c is not None:                                         # noqa: E712 (object column)
            n += 1
            same += c == bool(r.l1 is True or r.l2 is True or r.l1 == True or r.l2 == True)   # noqa: E712
        if r.l3 == True:                                                            # noqa: E712
            nl3 += 1
            implied += m is True
    out(f"coin bursts: live code and study agree on {same} of {n} moments; market bursts the study used: {implied} of {nl3} found by "
        f"the live code; {(time.time() - t0) / len(pick) * 1000:.0f} ms per moment on 2.0M recorded rows")
    db.close()
