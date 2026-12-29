"""R-12: cuánto dura el precio de salida de bet365 y que solo se apueste en ella."""
import numpy as np
import pandas as pd

from predictor.betting import bet365
from predictor.betting import first_hours as fh
from predictor.markets import oddspapi


def flat(t, a, b):
    return {oddspapi.WINNER: {"121": [[t, a, 1]], "122": [[t, b, 1]]}}


def test_how_long_a_price_lasts():
    quotes = [[900, 2.0, 1], [800, 2.2, 1], [780, 2.3, 1], [750, 2.1, 1], [700, 2.4, 1]]
    assert bet365.lasted(quotes, 2.2) == (800, 50)                      # la primera vez, aunque luego vuelva
    assert bet365.lasted(quotes, 2.4) == (700, 700)                     # hasta el inicio
    assert bet365.lasted(quotes, 3.0) is None
    assert bet365.lasted([[900, 2.2, 0], [800, 2.2, 1], [790, 2.2, 0]], 2.2) == (800, 10)      # cerrada no cuenta


def test_only_bet365_is_bet():
    d = pd.DataFrame({"id": ["x"], "tourney_id": ["t"], "tour": ["ATP"], "start": [pd.Timestamp("2026-04-01")], "target": [1.0],
                      "is_retirement": [0], "p_A": [.5]})
    rest = {"pinnacle": flat(1500, 1.95, 1.95), "betway.es": flat(1500, 1.9, 1.9)}

    def run(houses):
        snaps = fh.snapshots(d, {"x": houses}, 15, bet365.ALL)
        return fh.first_bets(d, snaps, pd.Series(.5, d.index), "A", np.array([.5, .5]), (oddspapi.ABROAD,))[0]
    assert run(rest | {"bet365": flat(1400, 2.4, 1.6)})["house"].tolist() == ["bet365"]
    assert run(rest | {"bwin.es": flat(1400, 2.4, 1.6), "bet365": flat(1400, 1.9, 1.9)}).empty


def test_bet365_is_asked_apart():
    lines = [{"id": "a", "asked": list(oddspapi.HOUSES), "houses": {}}, {"id": "b", "asked": ["bet365"], "houses": {}}]
    assert oddspapi.pending(["a", "b"], lines, (oddspapi.ABROAD,)) == [("a", ["bet365"])]
