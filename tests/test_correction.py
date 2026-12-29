"""Los árboles que corrigen la cuota de apertura (betting/correction.py), con partidos inventados."""
import numpy as np
import pandas as pd

from predictor.betting import correction, early


def _matches(n=6000, seed=0):
    """La casa se queda corta con el favorito en los Challenger; en el circuito principal acierta."""
    rng = np.random.default_rng(seed)
    real, main = rng.normal(0, 1, n), rng.random(n) < .5
    s = np.where(rng.random(n) < early.sigmoid(real), 1, -1)                    # de quién es el lado que ganó
    price = early.sigmoid(s * real * np.where(main, 1, .5))
    d = pd.DataFrame({"year": np.sort(rng.integers(2015, 2019, n)), "tourney_id": rng.integers(0, 200, n), "round": "R32", "best_of": 3,
                      "surface": "Clay", "level_source": np.where(main, "main", "challenger"), "neural": price, "avg_open": price})
    for h in early.HOUSES:
        d[f"{h}_open"], d[f"{h}_win_open_w"], d[f"{h}_win_open_l"] = price, .95 / price, .95 / (1 - price)
    for c in correction.PROFILE:
        d[c] = s * rng.normal(0, 1, n)
    return correction.add_columns(d).assign(start=early.logit(price)), s * real


def _swap(d):
    """Los mismos partidos vistos desde el otro jugador."""
    return d.assign(**{c: -d[c] for c in correction.SIDED})


def test_learns_where_the_house_is_wrong():
    d, real = _matches()
    past, now = d[d["year"] < 2018], d[d["year"] == 2018]
    z = correction.correct(past, now, seeds=1)
    miss = lambda x, k: np.abs(x - real[now.index])[k].mean()
    ch = (now["main"] == 0).to_numpy()
    assert miss(z, ch) < .6 * miss(now["start"].to_numpy(), ch)
    assert miss(z, ~ch) < .15                                                   # donde la casa acierta, casi no la mueve


def test_same_answer_from_either_side():
    d, _ = _matches(2000)
    past, now = d[d["year"] < 2018], d[d["year"] == 2018]
    np.testing.assert_allclose(correction.correct(past, now, seeds=1), -correction.correct(past, _swap(now), seeds=1), atol=1e-5)


def test_each_year_only_learns_from_the_past():
    d, _ = _matches(2500)
    changed = d.copy()
    last = d["year"] == 2018
    changed.loc[last, correction.SIDED] = -5.0
    a, b = correction.yearly(d, first=2017), correction.yearly(changed, first=2017)
    assert np.isnan(a[d["year"] < 2017]).all() and np.isfinite(a[d["year"] >= 2017]).all()
    np.testing.assert_array_equal(a[d["year"] == 2017], b[d["year"] == 2017])
