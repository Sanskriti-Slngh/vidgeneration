import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from motion import events
N = np.nan


def test_plain_continuation_is_not_a_restart():
    b, gone, t = events(np.linspace(0, 6, 31), 4.8); assert b == 0 and not gone and abs(t - 24 / 30) < 1e-9


def test_going_back_first_is_a_restart_but_bouncing_back_later_is_not():
    assert events(np.r_[np.linspace(0, -1.5, 10), np.linspace(-1.5, 6, 40)], 4.8)[0] == 1.5
    assert events(np.r_[np.linspace(0, 5, 20), np.linspace(5, -3, 20)], 4.8)[0] == 0


def test_vanishing_backwards_counts_and_hiding_ahead_does_not():
    assert events(np.r_[0, -.2, -.5, [N] * 8, -.4, .5, 2, 6], 4.8)[1]
    assert not events(np.r_[0, .4, .8, [N] * 8, 3, 6], 4.8)[1]
