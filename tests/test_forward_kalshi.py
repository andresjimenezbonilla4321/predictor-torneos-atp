"""La prueba en papel en Kalshi con partidos nuevos (V-08): no toca la reserva, pesos fijos y decide solo cuando toca."""
import json

import numpy as np
import pandas as pd
import pytest

from predictor.betting import clv, forward_kalshi
from predictor.common import RESERVE_START


def _orders(n, profit):
    return pd.DataFrame({"tourney_id": [f"t{i % 40}" for i in range(n)], "start": pd.Timestamp("2027-01-05"), "tour": "atp",
                         "stake": 40.0, "clv": 4.0, "profit": [profit + (20 if i % 2 else -20) for i in range(n)]})


def test_decides_only_when_there_are_enough_orders():
    assert all("todavía no se decide" in x for x in forward_kalshi.decision(_orders(199, 5), None))
    o = _orders(600, 10)
    price, profit = forward_kalshi.decision(o, o.head)
    assert "CUMPLE" in price and profit.endswith("-> CUMPLE")
    late = pd.concat([_orders(600, -10), _orders(5000, 90)], ignore_index=True)        # las que llegan después no la cambian
    assert forward_kalshi.decision(late, late.head)[1].endswith("no cumple")


def test_the_weights_do_not_learn_from_the_test():
    d = pd.DataFrame({"open": [.4, .6], "net": [.2, -.3], "close": [.9, .1]})
    both, alone = forward_kalshi.expected(d), forward_kalshi.expected(d.iloc[:1].assign(close=.2))
    assert both[0] == alone[0] == pytest.approx(clv.sigmoid(.6654 * clv.logit(.4) + .3457 * .2))


def test_only_tournaments_after_the_start(monkeypatch):
    """Un partido de la reserva solo sirve para saber a qué hora jugó cada uno."""
    old, new = pd.Timestamp("2026-12-31 23:00"), pd.Timestamp("2027-01-05 10:00")
    assert forward_kalshi.START > pd.Timestamp(RESERVE_START)
    events = pd.DataFrame({"event_ticker": ["VIEJO", "NUEVO"], "tour": "atp", "tournament": "X", "round": "R32", "qualifying": False,
                           "start": [old, new], "player_A": ["Uno Alfa", "Uno Alfa"], "player_B": ["Dos Beta", "Tres Gama"], "target": 1})
    others = pd.DataFrame({"tourney_id": "t", "round": "R32", "winner_id": [1], "loser_id": [3], "winner_name": ["Uno Alfa"],
                           "loser_name": ["Tres Gama"], "tourney_date": [pd.Timestamp("2027-01-04")], "is_qualifying": 0})
    lines = [json.dumps({"event": e, "prices": [[300, 50, 52, 51, 9], [5, 54, 56, 55, 9]]}) for e in ("VIEJO", "NUEVO")]
    monkeypatch.setattr(forward_kalshi.kalshi, "load_events", lambda tours, open_reserve: events)
    monkeypatch.setattr(forward_kalshi.kalshi, "_lines", lambda tour: lines if tour == "atp" else [])
    d, prices = forward_kalshi.load(others[clv.KEY].assign(p_w=.7), others)
    assert d["event_ticker"].tolist() == ["NUEVO"] == list(prices) and d["close"].tolist() == [.55]
    assert np.isfinite(d["free"].iloc[0]) and d["net"].iloc[0] == pytest.approx(clv.logit(.7))
