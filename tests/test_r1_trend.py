"""research/r1_trend.py: decisions use only past days; stops, gaps and coins that stop trading are handled."""
import numpy as np
import pandas as pd
import pytest

from research import r1_trend as R

DAY = R.DAY


def panel(n=140, seed=0, coins=("BTCUSDT", "AAAUSDT", "BBBUSDT")):
    rng = np.random.default_rng(seed)
    idx = np.arange(R.T0 - 100 * DAY, R.T0 + (n - 100) * DAY, DAY)
    P = {k: {} for k in ("o", "h", "l", "c", "qv")}
    for s in coins:
        c = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.03, n)))
        o = np.r_[100, c[:-1]]
        P["o"][s], P["c"][s] = o, c
        P["h"][s], P["l"][s] = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
        P["qv"][s] = np.full(n, 1e7)
    return {k: pd.DataFrame(v, index=idx) for k, v in P.items()}


def test_no_look_ahead():
    P = panel()
    d0 = R.trades(P)
    t = d0.ts.iloc[len(d0) // 2]
    Q = {k: v.copy() for k, v in P.items()}
    for k in Q:
        Q[k].loc[Q[k].index >= t] *= 3.0                          # everything from day t on changes ...
    d1 = R.trades(Q)
    a, b = (d[d.ts <= t].set_index(["symbol", "ts", "side"]) for d in (d0, d1))
    pd.testing.assert_frame_equal(a[["r28", "btc28", "stop", "T1", "T2"]], b[["r28", "btc28", "stop", "T1", "T2"]])


def test_stop_gap_time_exit_and_a_coin_that_stops_trading():
    P = panel()
    e_day = R.T0
    for k in "ohlc":
        P[k]["AAAUSDT"] = 100.0
    P["h"]["AAAUSDT"], P["l"]["AAAUSDT"] = 101.0, 99.0           # ATR 2% of price, stop 4%

    def get(p, sd):
        d = R.trades(p)
        return d[(d.symbol == "AAAUSDT") & (d.ts == e_day) & (d.side == sd)].iloc[0]
    x = get(P, 1)
    assert x.stop == pytest.approx(0.04) and x.gross == pytest.approx(0) and x.days == 5
    P["l"].loc[e_day + 2 * DAY, "AAAUSDT"] = 95.0                 # traded through the stop
    assert get(P, 1).gross == pytest.approx(-0.04) and get(P, 1).days == 3 and get(P, -1).gross == pytest.approx(0)
    P["o"].loc[e_day + 2 * DAY, "AAAUSDT"] = 90.0                 # opened beyond it: the open, not the stop
    assert get(P, 1).gross == pytest.approx(-0.10)
    Q = panel()
    for k in "ohlc":
        Q[k]["AAAUSDT"] = 100.0
    Q["h"]["AAAUSDT"], Q["l"]["AAAUSDT"] = 101.0, 99.0
    Q["c"].loc[e_day + DAY, "AAAUSDT"] = 98.0
    for k in Q:
        Q[k].loc[Q[k].index >= e_day + 2 * DAY, "AAAUSDT"] = np.nan
    assert get(Q, 1).gross == pytest.approx(-0.02)
