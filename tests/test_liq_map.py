"""research/r1_filters.py: the estimated liquidation map."""
import numpy as np
import pytest

from research.r1_filters import fuel


def bars(n=50, px=100.0):
    return np.arange(n) * 300_000, np.full(n, px), np.full(n, px), np.full(n, px), np.full(n, 1000.0), np.ones(n)


def test_new_shorts_above_price_feed_a_long_grind():
    t, hi, lo, px, oi, vol = bars()
    oi[10:] = 1100.0                                             # 100 coins of new positions opened at 100
    f, _ = fuel(t, hi, lo, px, oi, vol, entry=100.0, side=1)
    assert f == pytest.approx(0.1 * 100 * 101.0)                 # only 50x (liquidated at 101) lies within +2%
    f, _ = fuel(t, hi, lo, px, oi, vol, entry=100.0, side=-1)
    assert f == pytest.approx(0.1 * 100 * 99.0)                  # longs below feed a short grind


def test_cluster_is_gone_once_price_reached_it_and_shrinks_as_positions_close():
    t, hi, lo, px, oi, vol = bars()
    oi[10:] = 1100.0
    hi2 = hi.copy()
    hi2[30] = 101.5                                              # price already swept 101
    assert fuel(t, hi2, lo, px, oi, vol, 100.0, 1)[0] == 0
    oi[40:] = 990.0                                              # 10% of positions closed since
    assert fuel(t, hi, lo, px, oi, vol, 100.0, 1)[0] == pytest.approx(0.1 * 100 * 0.9 * 101.0)


def test_impossible_open_interest_jumps_are_ignored():
    t, hi, lo, px, oi, vol = bars()
    oi[10:] = 5000.0
    assert fuel(t, hi, lo, px, oi, vol, 100.0, 1)[0] == 0
