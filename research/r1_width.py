"""Check of the sceptic's claim (docs/HYPOTHESES.md R1): is the 1% stop the problem, or has the entry no edge?
Same early grinds, same 2:1 shape, 1x to 5x as wide. Run: python -m research.r1_width -> docs/results/r1_width.txt"""
import numpy as np
import pandas as pd

from research.common import EVENTS, Tee, load_paths, r3_mask

from lts import aim as A
from lts import validate as V
from lts.fees import fees

out = Tee("r1_width.txt")
ev = pd.read_parquet(EVENTS, columns=["symbol", "ts", "side", "r_24h", "r2_24h", "hours_with24", "r2_6h", "hours_with6", "big6"])
r3 = r3_mask(ev)
pick = np.r_[np.flatnonzero(r3), np.random.default_rng(1).choice(np.flatnonzero(~r3), 15_000, replace=False)]
ev, r3 = ev.iloc[pick].reset_index(drop=True), r3[pick]
post, _ = load_paths(ev[["symbol", "ts"]], 289)
f = fees()
out("Early grinds 22 Oct 2025 - 16 Nov 2026 (15,000 random + every steady one), market entry, 24h. gross = before fees and slippage")
for t, s in ((0.02, 0.01), (0.04, 0.02), (0.06, 0.03), (0.10, 0.05)):
    o = A.outcomes(post, ev.side.to_numpy(), (t,), (s,), (24,))[(t, s, 24)]
    gross = o.net + f.entry + np.where(o.kind == A.TARGET, f.target, f.stop)
    for lab, m in (("random grinds", ~r3), ("steady grinds", r3)):
        m = m & np.isfinite(o.net)
        st, b = V.stats(o.net[m], ev.ts.to_numpy()[m]), V.both_t(o.net[m], ev.ts.to_numpy()[m])
        out(f"  +{t:.0%}/-{s:.0%} {lab}: n {st['n']:>6} won {st['win']:.1%} gross {gross[m].mean():+.3%} net {st['mean']:+.3%} "
            f"t day {st['t_day']:+.1f} / trade {b['t_trade']:+.1f}; net without the best 5 days {b['mean_wo_best']:+.3%}")
