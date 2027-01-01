"""The standing forward test (docs/HYPOTHESES.md F1): frozen rules scored by the server itself on moments that did not
exist when the rules were written. Only a rule that reaches the full pass bar here can reopen the signal gate."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np

from . import validate as V
from .db import DB

START = int(datetime(2027, 1, 2, tzinfo=timezone.utc).timestamp() * 1000)
RULES = {"steady": "all-day steady grind", "calm": "no liquidation burst", "steady_calm": "steady and no burst (would send)"}
KEYS = ("r_24h", "r2_24h", "hours_with24", "r2_6h", "hours_with6", "big6", "first", "calm")


def sending_rule(gs) -> str | None:
    if gs.selector != "steady" or gs.steady_eval != "hour_close_first":
        return None                                     # the forward test only covers the rule as it is frozen here
    return "steady_calm" if gs.skip_after_liquidations else "steady"


def _stats(r: np.ndarray, ts: np.ndarray, stop: float) -> dict:
    st = V.stats(r, ts)
    if not st["n"]:
        return {"n": 0}
    b = V.both_t(r, ts)
    return {"n": st["n"], "days": st["days"], "span_days": st["span_days"], "win": st["win"], "mean": st["mean"],
            "net": st["mean"] * stop, "se_day": st.get("se_day", float("nan")) * stop, "t_day": st["t_day"],
            "t_trade": b["t_trade"], "mean_wo_best": b["mean_wo_best"], "months_pos": st["months_pos"],
            "n_months": st["n_months"]}


def evaluate(cfg, db: DB, now: int | None = None, start: int = START) -> dict:
    """Score every rule and store the result (kv 'arena'); called hourly after the outcomes are labelled."""
    from .grindsignal import plan_name, steady
    gs = cfg.grindsignal
    pl = gs.plans[gs.primary]
    cols = ", ".join(f"json_extract(all_factors, '$.{k}') AS {k}" for k in KEYS)
    rows = [dict(r) for r in db.query(
        f"SELECT ts, json_extract(outcomes, ?) AS net, {cols} FROM grind_live WHERE ts>=? AND outcomes IS NOT NULL "
        f"AND json_extract(all_factors, '$.first')=1 ORDER BY ts", (f'$.plans."{plan_name(pl)}"', start))]
    rows = [r for r in rows if r["net"] is not None]
    ts = np.array([r["ts"] for r in rows], np.int64)
    res = np.array([r["net"] for r in rows], float) / pl["stop"]
    st = np.array([steady(r, gs) for r in rows], bool)
    calm = np.array([r["calm"] == 1 for r in rows], bool)
    masks = {"steady": st, "calm": calm, "steady_calm": st & calm}
    out = {"ts": now or int(time.time() * 1000), "start": start, "plan": plan_name(pl), "bar": V.BAR,
           "benchmark": _stats(res, ts, pl["stop"]), "rules": {k: _stats(res[m], ts[m], pl["stop"]) for k, m in masks.items()}}
    names = list(RULES)
    corr = {f: dict(zip(names, V.holm([out["rules"][n].get(f, 0.0) if out["rules"][n]["n"] else 0.0 for n in names])))
            for f in ("t_day", "t_trade")}
    for n in names:
        r = out["rules"][n]
        ok, why = V.passes_discovery(r, min(corr["t_day"][n], corr["t_trade"][n]))
        if not r.get("mean_wo_best", -1) > 0:
            ok, why = False, why + ["not positive without its best 5 days"]
        why = ["no sign of an edge yet" if "corrected t -inf" in w else w for w in why]
        r.update(desc=RULES[n], passed=bool(ok), missing=why)
    clean = json.loads(json.dumps(out), parse_constant=lambda _: None)
    db.set("arena", clean)
    return clean


def passed_record(db, gs) -> dict | None:
    """The forward record of the rule that sends, once it has passed; else None (the gate keeps the tested record)."""
    k = sending_rule(gs)
    a = db.get("arena") if db is not None and k else None
    r = ((a or {}).get("rules") or {}).get(k) or {}
    return r if r.get("passed") else None
