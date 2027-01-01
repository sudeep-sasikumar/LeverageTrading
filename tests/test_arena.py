"""The standing forward test (lts/arena.py), the liquidation veto (lts/liqstate.py) and the gate they feed."""
import asyncio
import json
import time
from types import SimpleNamespace

import numpy as np

from lts import arena, gate, liqstate
from lts import grindsignal as GS
from lts.config import Config
from lts.db import DB
from lts.grindlab import ensure_live_schema
from lts.microstructure import ensure_schema
from lts.signals import SignalEngine

DAY, HOUR, MIN = liqstate.DAY, liqstate.HOUR, liqstate.MIN
T = arena.START + 20 * DAY
PLAN = "5x +2.00% / -1.00%"


def liq(db, sym, ts, side, usd):
    db.execute("INSERT INTO liquidations VALUES (?,?,?,1,1,?)", (sym, ts, side, usd))


def quiet_db(tmp_path):
    db = DB(tmp_path / "l.sqlite")
    ensure_schema(db)
    ensure_live_schema(db)
    for h in range(8 * 24):                                        # a quiet, two-sided week
        for side in ("long_liq", "short_liq"):
            liq(db, "BTCUSDT", T - 8 * DAY + h * HOUR + 7 * MIN, side, 1_000 + 10 * (h % 24))
    return db


def test_bursts_in_the_coin_and_the_market(tmp_path):
    db = quiet_db(tmp_path)
    row = lambda: [{"symbol": "AAAUSDT"}]
    r = row(); liqstate.annotate(db, r, T)
    assert r[0] == {"symbol": "AAAUSDT", "liq_market": False, "liq_coin": False, "calm": True}
    liq(db, "AAAUSDT", T - 5 * MIN, "short_liq", 1_500)            # small: under $10,000
    r = row(); liqstate.annotate(db, r, T); assert r[0]["liq_coin"] is False
    liq(db, "AAAUSDT", T - 4 * MIN, "short_liq", 50_000)           # a one-sided burst, in the coin and the market
    r = row(); liqstate.annotate(db, r, T)
    assert r[0]["liq_coin"] and r[0]["liq_market"] and r[0]["calm"] is False
    liq(db, "AAAUSDT", T - 3 * MIN, "long_liq", 50_000)            # both sides alike: not one-sided
    r = row(); liqstate.annotate(db, r, T); assert r[0]["liq_coin"] is False
    liq(db, "BTCUSD_PERP", T - MIN, "long_liq", 9e9)               # old mis-sized coin-margined rows are ignored
    r = row(); liqstate.annotate(db, r, T); assert r[0]["liq_market"] is False
    liq(db, "AAAUSDT", T + MIN, "long_liq", 9e9)                   # the future is never used
    r2 = row(); liqstate.annotate(db, r2, T); assert r2 == r


def test_too_little_recorded_is_unknown_not_calm(tmp_path):
    db = DB(tmp_path / "e.sqlite")
    r = [{"symbol": "AAAUSDT"}]
    liqstate.annotate(db, r, T)                                    # no table at all
    assert r[0]["calm"] is None
    ensure_schema(db); liq(db, "AAAUSDT", T - HOUR, "long_liq", 1)
    liqstate.annotate(db, r, T); assert r[0]["calm"] is None


def grinds(db, n_days, per_day, net, steady=True, calm=1, start=arena.START):
    f = {"r_24h": 0.1, "r2_24h": 0.85 if steady else 0.5, "hours_with24": 16, "r2_6h": 0.93, "hours_with6": 5, "big6": 0.3,
         "first": True, "calm": bool(calm)}
    for d in range(n_days):
        for i in range(per_day):
            db.execute("INSERT INTO grind_live(symbol, ts, side, price, score, all_factors, outcomes) VALUES (?,?,1,1,1,?,?)",
                       (f"C{i}{steady}{calm}USDT", start + d * DAY + i * HOUR, json.dumps(f), json.dumps({"plans": {PLAN: net(d, i)}})))


def test_a_rule_passes_only_on_enough_new_results_and_then_opens_the_gate(tmp_path):
    cfg, db = Config(), DB(tmp_path / "a.sqlite")
    ensure_live_schema(db)
    gs, rng = cfg.grindsignal, np.random.default_rng(2)
    grinds(db, 40, 4, lambda d, i: 0.018, start=arena.START - 60 * DAY)           # before the start: never counted
    assert arena.evaluate(cfg, db)["benchmark"]["n"] == 0 and arena.passed_record(db, gs) is None
    good = {(d, i): 0.018 if rng.random() < 0.75 else -0.0124 for d in range(90) for i in range(4)}
    grinds(db, 30, 4, lambda d, i: good[d, i])
    a = arena.evaluate(cfg, db)
    assert a["rules"]["steady_calm"]["n"] == 120 and not a["rules"]["steady_calm"]["passed"]     # good, but too early
    assert not (gate.expected_net(gs, None, db) or {}).get("source", "").startswith("passed")
    db.execute("DELETE FROM grind_live")
    grinds(db, 90, 4, lambda d, i: good[d, i])
    grinds(db, 90, 4, lambda d, i: -0.0124, calm=0)                               # bursts: losers
    grinds(db, 90, 4, lambda d, i: -0.0124, steady=False)
    a = arena.evaluate(cfg, db)
    assert a["rules"]["steady_calm"]["passed"] and not a["rules"]["steady"]["passed"] and a["benchmark"]["n"] == 1080
    ex = gate.expected_net(gs, None, db)
    assert ex["source"] == "passed the live forward test" and ex["net"] > 0 and gate.passed_bar(gs, None, db)
    gs.skip_after_liquidations = False                                            # a different rule did not pass
    assert arena.passed_record(db, gs) is None
    gs.skip_after_liquidations, gs.steady_eval = True, "rolling_5m"
    assert arena.passed_record(db, gs) is None


def test_a_call_needs_calm_even_when_the_gate_is_open(tmp_path):
    from tests.test_grindsignal import NOW, Notifier, cand, steady_row
    cfg, db, tg = Config(), DB(tmp_path / "v.sqlite"), Notifier()
    cfg.grindsignal.require_positive_ev = False
    st = {"selector": "steady", "p_min": -1.0, "steady": steady_row(), "levels": {"block": [], "cushion": []}}
    cs = [cand(cfg, f"{n}USDT", None) | st | {"calm": v} for n, v in (("CALM", True), ("BURST", False), ("UNKNOWN", None))]
    asyncio.run(SignalEngine(cfg, db, None, tg).decide(cs, None, NOW))
    assert [c["decision"] for c in cs] == ["sent", "skipped:after_liquidations", "skipped:no_liquidation_data"]


def test_every_first_detection_is_recorded_with_its_liquidation_state(tmp_path):
    from lts.service import Service
    cfg, db = Config(), quiet_db(tmp_path)
    db.set("grind_first_seeded", T - DAY)
    me = SimpleNamespace(cfg=cfg, db=db, gs_bundle=None, gs_loaded=time.time(), grind_levels=lambda rows, db=None: None)
    row = lambda t: {"symbol": "AAAUSDT", "ts": t, "side": 1, "price": 1.0, "score": 3, "model_p": None, "checks": {},
                     "r_24h": 0.02, "r2_24h": 0.5, "hours_with24": 12, "r2_6h": 0.8, "hours_with6": 4, "big6": 0.4}
    assert len(Service.grinds_to_record(me, [row(T - 20 * MIN)], T - 20 * MIN)) == 1
    k = Service.grinds_to_record(me, [row(T)], T)                  # first hour close, 20 minutes after the last record
    assert len(k) == 1 and k[0]["first"] and k[0]["calm"] is True
    GS.record_grinds(db, k, None)
    f = json.loads(db.query("SELECT all_factors FROM grind_live WHERE ts=?", (T,))[0]["all_factors"])
    assert f["first"] is True and f["calm"] is True
