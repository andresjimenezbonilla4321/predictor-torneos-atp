"""La vara del precio de cierre (S-28)."""
import numpy as np
import pandas as pd

from predictor.betting.closing import cheaper, passes


def _market(edge, n=6000, seed=0, lie=0.0):
    """Partidos en los que la casa paga `edge` de más a uno de los dos, elegido al azar. El cierre acierta, salvo que `lie` lo infle."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(.3, .7, n)                                    # del jugador A
    a_won = rng.random(n) < p
    fair = np.where(a_won, p, 1 - p)
    side_a = rng.random(n) < .5                                   # el lado mal puesto no depende de quién gana
    good = side_a == a_won
    odds = lambda q, better: (1 + np.where(better, edge, -.05)) / q
    return pd.DataFrame({"year": 2022, "tourney_id": np.arange(n) // 30, "is_retirement": 0, "bf_close": fair + np.where(good, lie, -lie),
                         "b365_win_open_w": odds(fair, good), "b365_win_open_l": odds(1 - fair, ~good)})


def test_only_bets_where_the_price_beats_the_close():
    d = _market(.10, 50)
    b = cheaper(d, d["bf_close"])
    assert len(b) == 50 and np.allclose(b["edge"], .10)
    assert np.allclose(b["profit"], np.where(b["profit"] > -1, b["odds"] - 1, -1))
    assert cheaper(_market(-.01, 50), _market(-.01, 50)["bf_close"]).empty


def test_passes_when_the_close_is_right_and_fails_when_it_promises_too_much():
    d = _market(.10)
    assert passes(cheaper(d, d["bf_close"]))
    wrong = _market(-.05, lie=.08)                                # el cierre dice que hay ventaja y no la hay
    b = cheaper(wrong, wrong["bf_close"])
    assert len(b) > 5000 and not passes(b)
