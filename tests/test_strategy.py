"""La estrategia conjunta (betting/strategy.py), con partidos inventados."""
import numpy as np
import pandas as pd
import pytest

from predictor.betting import staking, strategy


def _matches(n=300, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(.2, .8, n)
    return pd.DataFrame({"year": 2020, "tourney_id": rng.integers(0, 30, n), "level_source": "main", "is_retirement": 0, "avg_close": p,
                         "b365_win_open_w": .95 / p, "b365_win_open_l": .95 / (1 - p),
                         "start": pd.Timestamp("2020-01-01") + pd.to_timedelta(rng.integers(0, 60 * 24, n), unit="h")}), p


def test_both_signals_must_see_value():
    d, p = _matches()
    a, b = np.clip(p + .2, 0, .99), np.clip(p - .2, .01, 1)              # una ve valor en el ganador y la otra en el perdedor
    both = np.minimum(a, b), np.maximum(a, b)
    assert len(strategy.bets(d, (a, a), .05)) and len(strategy.bets(d, (b, b), .05))
    assert not len(strategy.bets(d, both, .05))
    assert len(strategy.bets(d, (np.minimum(a, a), np.maximum(a, a)), .05)) == len(strategy.bets(d, (a, a), .05))


def test_stakes_respect_the_limits():
    d, p = _matches()
    b = strategy.bets(d, (np.clip(p + .2, 0, .99),) * 2, .05)
    assert b["when"].is_monotonic_increasing and (b["stake"] <= staking.MAX_BET + 1e-12).all()
    assert b.groupby(b["when"].dt.date)["stake"].sum().max() <= staking.MAX_DAY + 1e-12
    b = strategy.bets(d.assign(start=pd.Timestamp("2020-01-01")), (np.clip(p + .2, 0, .99),) * 2, .05)
    assert b["stake"].sum() == pytest.approx(staking.MAX_DAY)            # todos el mismo día: se llena y no se pasa


def test_roi_weighs_what_is_staked_and_bank_finds_the_worst_fall():
    b = pd.DataFrame({"tourney": range(6), "stake": [.02, .01, .01, .01, .01, .01], "profit": [1, -1, -1, -1, -1, 1.0],
                      "retired": False, "when": pd.date_range("2020-01-01", periods=6)})
    assert strategy.roi(b)[0] == pytest.approx((.02 - .04 + .01) / .07)
    end, fall = strategy.bank(b)
    assert end == pytest.approx(1.02 * .99 ** 4 * 1.01) and fall == pytest.approx(1 - .99 ** 4)
