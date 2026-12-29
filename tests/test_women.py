"""S-02: la estrategia masculina copiada tal cual en el tenis femenino."""
import numpy as np
import pandas as pd

from predictor.betting import early
from predictor.betting.strategy import PERIODS
from predictor.betting.women import LAST_SEEN, expected, signal


def _table(years, seed):
    r = np.random.default_rng(seed)
    n = len(years)
    house = r.uniform(.2, .8, n)
    return pd.DataFrame({"year": years, "neural": r.uniform(.2, .8, n), "lad_open": house, "uni_open": house, "bf_close": house})


def test_network_never_sees_the_years_it_predicts():
    assert all(last < PERIODS[period][0] for period, last in LAST_SEEN.items())


def test_weights_come_only_from_earlier_men_matches():
    men, women = _table(np.repeat([2020, 2021, 2022, 2023], 200), 1), _table(np.repeat([2022, 2023], 50), 2)
    p = signal(women, men)
    later = men.copy()
    later.loc[later["year"] >= 2022, "neural"] = .01                        # lo que pase desde 2022 no cambia 2022
    q = signal(women, later)
    now = (women["year"] == 2022).to_numpy()
    assert np.allclose(p[now], q[now]) and not np.allclose(p[~now], q[~now])
    x = np.column_stack([early.logit(men["lad_open"]), early.logit(men["neural"])])[men["year"] < 2022]
    mine = np.column_stack([early.logit(women["lad_open"]), early.logit(women["neural"])])[now] @ early.fit(x)
    assert np.allclose(p[now], early.sigmoid(mine))


def test_match_without_two_other_houses_gives_no_signal():
    men, women = _table(np.repeat([2020, 2021], 200), 1), _table(np.repeat([2022], 5), 2)
    women.loc[0, "uni_open"] = np.nan
    assert np.isnan(signal(women, men)[0]) and np.isfinite(signal(women, men)[1:]).all()


def test_expected_profit_uses_the_side_of_the_bet():
    men, women = _table(np.repeat([2022, 2023], 300), 1), _table(np.repeat([2022], 2), 2)
    b = pd.DataFrame({"odds": [2.0, 2.0], "profit": [1.0, -1.0]}, index=[0, 0])       # a la ganadora y a la perdedora del mismo partido
    a, c = expected(women, b, men)
    assert np.isclose(a + c, 0)                                                         # a cuota 2, lo que gana una lo pierde la otra
