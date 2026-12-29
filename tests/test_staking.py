"""Cuánto apostar: Kelly, topes por apuesta y por día, y la simulación de la ruina."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from predictor.betting import staking
from predictor.betting.paper import Ledger

NOW = datetime(2030, 1, 5, tzinfo=timezone.utc)


def _bets(n=60, p=0.55, odds=2.0, truth=0.5, per_day=3):
    days = pd.Timestamp("2030-01-07") + pd.to_timedelta(np.arange(n) // per_day, unit="D")
    return pd.DataFrame({"date": days, "p": p, "odds": odds, "truth": truth})


def test_kelly():
    assert staking.kelly(0.55, 2.0) == pytest.approx(0.10)
    assert staking.kelly(0.40, 2.0) == 0                                    # sin valor no se apuesta
    assert staking.fractions(0.55, 2.0, max_bet=1) == pytest.approx(0.025)  # un cuarto
    assert staking.fractions(0.55, 2.0, max_bet=0.01) == pytest.approx(0.01)


def test_day_limit_goes_in_order():
    f = staking.fractions([0.6] * 5, [2.0] * 5, ["a", "a", "a", "a", "b"], max_bet=0.01, max_day=0.025)
    assert f == pytest.approx([0.01, 0.01, 0.005, 0, 0.01])


def test_ruin_extremes():
    assert staking.simulate(_bets(truth=0.0), 0.02, 0.05, runs=50, n=200)[0] == 1
    risk, final = staking.simulate(_bets(truth=1.0), 0.02, 0.05, runs=50, n=200)
    assert risk == 0 and (final > 1).all()
    assert staking.simulate(_bets(truth=0.0), 0.0025, 0.05, runs=50, n=200)[0] == 0         # perder 200 seguidas al 0,25 %


def test_simulation_matches_a_plain_loop():
    bets, runs = _bets(p=0.6, truth=0.48), 3000
    risk, final = staking.simulate(bets, 0.03, 0.05, runs=runs, n=300)
    f = staking.fractions(bets["p"], bets["odds"], bets["date"], 0.03, 0.05)
    days = [f[k:k + 3] for k in range(0, len(f), 3)]
    weeks = [days[k:k + 7] for k in range(0, len(days), 7)]
    rng, ruined, end = np.random.default_rng(1), 0, []
    for _ in range(runs):
        money = lowest = 1.0
        n = 0
        while n < 300:
            for day in weeks[rng.integers(len(weeks))]:
                money *= 1 + (day * np.where(rng.random(len(day)) < 0.48, 1, -1)).sum()
                lowest, n = min(lowest, money), n + (day > 1e-9).sum()
        ruined += lowest <= staking.RUIN
        end.append(money)
    assert 0.05 < risk < 0.95 and risk == pytest.approx(ruined / runs, abs=0.05)
    assert np.median(final) == pytest.approx(np.median(end), rel=0.05)


def test_zero_cases_is_not_zero_risk():
    assert staking.upper(0.0, 10000) == pytest.approx(0.00038, abs=0.00002)
    assert staking.upper(0.0099, 10000) > staking.LIMIT


def test_stake_follows_the_ledger(tmp_path):
    ledger = Ledger(tmp_path / "a.db")
    start = NOW + timedelta(days=1)

    def add(n, stake, where="Casa"):
        return ledger.append("bet", {"pick": f"J{n}", "rival": f"R{n}", "start": start.isoformat(), "where": where, "odds": 2.0, "p": 0.6,
                                     "stake": stake, "model": {}}, NOW)

    assert staking.next_stake(ledger, 0.6, 2.0, start) == pytest.approx(0.25)
    assert staking.next_stake(ledger, 0.4, 2.0, start) == 0
    first = add(1, 4.9)
    assert staking.next_stake(ledger, 0.6, 2.0, start) == pytest.approx(0.1)                    # lo que queda del tope del día
    add(2, 0.1)
    assert staking.next_stake(ledger, 0.6, 2.0, start) == 0
    assert staking.next_stake(ledger, 0.6, 2.0, start + timedelta(days=1)) == pytest.approx(0.25)
    ledger.append("settle", {"bet": first, "close": 0.5, "paid": 2.0, "start": start.isoformat(), "late": False, "group": "x",
                             "source": "a mano"}, start + timedelta(hours=3))
    assert staking.capital(ledger) == pytest.approx(104.9)
