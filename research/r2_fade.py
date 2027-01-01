"""Exploration, not a registered test: R2 found grinds do worse right after the other side was liquidated. Does
trading AGAINST them pay? Same moments (L1, L3), opposite direction, the trader's plan. Anything found here is an idea
to register for 2027 data, never evidence. Run: python -m research.r2_fade -> docs/results/r2_fade.txt"""
import numpy as np
import pandas as pd

from research import r2_liquidations as R
from research.common import Tee

from lts import validate as V
from lts.fees import fees

cap = {}
real = R.GS.plan_outcomes


def both(post, side, plans, hours):                     # capture the same moments traded the other way round
    cap["fade"] = {p: real(post, -np.asarray(side), [pl], hours)[R.GS.plan_label(pl)]
                   for p, pl in (("+2%/-1%", R.PLAN), ("+1%/-0.5%", {"leverage": 10, "target": 0.01, "stop": 0.005}),
                                 ("+3.33%/-1%", {"leverage": 3, "target": 0.0333, "stop": 0.01}),
                                 ("+5%/-0.75%", {"leverage": 2, "target": 0.05, "stop": 0.0075}))}
    return real(post, side, plans, hours)


R.GS.plan_outcomes = both


class Quiet:
    def __init__(self, *_):
        pass

    def __call__(self, *_):
        pass


R.Tee = Quiet
frames = {}
_re = pd.DataFrame.reindex


def keep(self, *a, **k):
    out = _re(self, *a, **k)
    if "l1" in out.columns and "l3" in out.columns:
        frames["f"] = out
    return out


pd.DataFrame.reindex = keep
R.rules()
pd.DataFrame.reindex = _re
out = Tee("r2_fade.txt")
ev = pd.read_parquet(R.RD / "forward_events.parquet")
f, fee = frames["f"], fees()
out(f"EXPLORATION ONLY. Fading grinds right after forced liquidations, 17 Nov - 31 Dec 2026. Round trip costs about {fee.entry + fee.stop:.2%}.")
for col, lab in (("l1", "coin's other side liquidated (L1)"), ("l3", "market cascade (L3)"), (None, "every early grind, faded")):
    m = np.ones(len(ev), bool) if col is None else f[col].eq(True).to_numpy()
    for p, net in cap["fade"].items():
        ok = m & np.isfinite(net)
        b = V.both_t(net[ok], ev.ts.to_numpy()[ok])
        out(f"  {lab:<36} {p:<12} n {ok.sum():>5} won {(net[ok] > 0).mean():.1%} net {net[ok].mean():+.3%} t {b['t_trade']:+.1f} "
            f"w/o best 5 days {b['mean_wo_best']:+.3%}")
