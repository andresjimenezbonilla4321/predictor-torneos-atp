"""R-09: la regla de entrar pronto usa solo precios ya vistos y tiene que aguantar 15 minutos."""
import numpy as np
import pandas as pd

from predictor.betting import first_hours as fh
from predictor.markets.oddspapi import WINNER

W = {"A": np.array([.5, .5]), "B": np.array([.5, .5])}


def book(a, b):
    return {WINNER: {"121": a, "122": b}}


def flat(t, a, b):
    return book([[t, a, 1]], [[t, b, 1]])


def run(houses, rule, p_net=.5, hold=15):
    d = pd.DataFrame({"id": ["x"], "tourney_id": ["t"], "tour": ["ATP"], "start": [pd.Timestamp("2026-02-01")], "target": [1.0],
                      "is_retirement": [0], "p_A": [p_net]})
    return fh.first_bets(d, fh.snapshots(d, {"x": houses}, hold), pd.Series(.5, d.index), rule, W[rule])


def test_house_out_of_line_is_bet_only_if_it_holds():
    rest = {"pinnacle": flat(1500, 1.95, 1.95), "betway.es": flat(1500, 1.9, 1.9)}
    b, seen = run(rest | {"bwin.es": flat(1400, 2.4, 1.6)}, "A")
    assert seen == 1 and b["house"].tolist() == ["bwin.es"] and b["odds"].tolist() == [2.4] and b["t"].tolist() == [1400]
    gone = book([[1400, 2.4, 1], [1390, 1.95, 1]], [[1400, 1.6, 1], [1390, 1.9, 1]])      # a los 10 minutos ya no estaba
    b, seen = run(rest | {"bwin.es": gone}, "A")
    assert seen == 1 and b.empty
    assert len(run(rest | {"bwin.es": gone}, "A", hold=0)[0]) == 1


def test_needs_two_other_houses_and_three_hours():
    assert run({"pinnacle": flat(1500, 1.95, 1.95), "bwin.es": flat(1400, 2.4, 1.6)}, "A")[0].empty
    rest = {"pinnacle": flat(1500, 1.95, 1.95), "betway.es": flat(1500, 1.9, 1.9)}
    assert run(rest | {"bwin.es": flat(170, 2.4, 1.6)}, "A")[0].empty


def test_pinnacle_is_never_the_one_that_pays():
    rest = {"bwin.es": flat(1500, 1.9, 1.9), "betway.es": flat(1500, 1.9, 1.9), "pinnacle": flat(1400, 2.6, 1.55)}
    assert run(rest, "A")[1] == 0


def test_rule_b_uses_the_net_and_both_players_alike():
    houses = {"bwin.es": flat(1400, 1.95, 1.85)}
    a, b = run(houses, "B", .9)[0], run(houses, "B", .1)[0]
    assert a["odds"].tolist() == [1.95] and a["profit"].iloc[0] > 0
    assert b["odds"].tolist() == [1.85] and b["profit"].tolist() == [-1.0]
    assert run(houses, "B", .5)[0].empty
