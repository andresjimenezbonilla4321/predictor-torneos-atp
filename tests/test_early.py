"""Cuotas de apertura (markets/opening.py) y apuestas al abrir (betting/early.py), sin archivos."""
import numpy as np
import pandas as pd
import pytest

from predictor.betting import early
from predictor.markets import opening


def raw(dates, formatted, **extra):
    n = len(dates)
    d = pd.DataFrame({"match_date": dates, "match_date_formatted": formatted, "tour": "ATP", "tournament": "Madrid", "round": "final",
                      "player_a": "Carlos Alcaraz", "player_b": "Jannik Sinner", "completed": True, "total_games_a": 12,
                      "total_games_b": 6}, index=range(n))
    for house in opening.HOUSES.values():
        for end in opening.STAGES.values():
            for col in ("odds_a", "odds_b", "odds_handicap_a", "odds_handicap_b", "odds_over", "odds_under"):
                d[f"{house}_{col}{end}"] = 1.9
        d[f"{house}_handicap"], d[f"{house}_total_games_line"] = -2.5, 22.5
    return d.assign(**extra)


def test_opening_closes_the_reserve_and_reads_the_day_before_the_month():
    """El 2 de diciembre de 2026 escrito 02.12.2026 no puede colarse como si fuera el 12 de febrero."""
    d = opening.tidy(raw(["02.12.2026", "12.02.2026", "02.12.2025"], ["2026-12-02 10:00", "2026-02-12 10:00", "2025-02-12 10:00"]))
    assert d["start"].dt.strftime("%Y-%m-%d").tolist() == ["2026-02-12"]     # fuera la reserva y las fechas que no coinciden
    assert "bf_win_open_w" not in d and d["round"].tolist() == ["Final"]


def test_opening_drops_impossible_prices():
    a, b = opening.valid_pair(pd.Series([1.8, 1.8, 1.0, 5.0, 1.2]), pd.Series([2.0, np.nan, 9.0, 5.0, 1.2]))
    assert a.notna().tolist() == b.notna().tolist() == [True, False, False, False, False]


def matches(n=400, seed=0):
    """Partidos inventados en los que la apertura no recoge algo que la red sí sabe."""
    rng = np.random.default_rng(seed)
    price, extra = rng.normal(0, 1, n), rng.normal(0, 1, n)
    won = rng.random(n) < early.sigmoid(price + extra)
    s = np.where(won, 1, -1)                                  # todo se escribe desde el lado del ganador
    p = early.sigmoid(s * price)
    d = pd.DataFrame({"year": np.sort(rng.integers(2015, 2024, n)), "tourney_id": rng.integers(0, 40, n), "level_source": "main",
                      "is_retirement": 0, "neural": early.sigmoid(s * extra), "b365_win_open_w": 0.95 / p,
                      "b365_win_open_l": 0.95 / (1 - p)})
    d["b365_open"], d["avg_close"] = p, early.sigmoid(s * (price + extra))
    return d


def test_forward_only_uses_earlier_years():
    d = matches()
    base = early.forward([d["b365_open"], d["neural"]], d["year"])
    changed = d.assign(neural=np.where(d["year"] >= 2020, .5, d["neural"]))
    other = early.forward([changed["b365_open"], changed["neural"]], changed["year"])
    before = (d["year"] < 2020).to_numpy()
    assert np.isnan(base[(d["year"] == 2015).to_numpy()]).all()
    np.testing.assert_allclose(base[before], other[before])
    assert not np.allclose(base[~before], other[~before])


def test_forward_does_not_care_who_is_written_first():
    d = matches()
    a = early.forward([d["b365_open"], d["neural"]], d["year"])
    w = early.fit(np.column_stack([early.logit(d["b365_open"]), early.logit(d["neural"])]))
    x = np.column_stack([early.logit(1 - d["b365_open"]), early.logit(1 - d["neural"])])
    np.testing.assert_allclose(early.sigmoid(x @ w), 1 - early.sigmoid(-x @ w))
    assert np.nanmin(a) > 0 and np.nanmax(a) < 1


def test_bets_pay_only_the_winner_and_need_value():
    d = matches()
    b = early.bets(d, d["avg_close"], "b365", "open", .05)
    assert (b["value"] > .05).all() and len(b) < 2 * len(d)
    assert set(np.round(b.loc[b["profit"] < 0, "profit"], 9)) == {-1.0}
    np.testing.assert_allclose(b["clv"], b["value"])                           # aquí la probabilidad es la del propio cierre
    everything = early.bets(d, np.full(len(d), .5), "b365", "open", -1)
    assert len(everything) == 2 * len(d) and (everything["profit"] > -1).sum() == len(d)


def test_commission_is_paid_only_on_what_is_won():
    d = matches()
    free, paid = (early.bets(d, np.full(len(d), .5), "b365", "open", -1, c) for c in (0, .05))
    won = free["profit"] > 0
    np.testing.assert_allclose(paid.loc[won.to_numpy(), "profit"], .95 * free.loc[won.to_numpy(), "profit"])
    assert (paid.loc[(free["profit"] == -1).to_numpy(), "profit"] == -1).all()


def test_a_rule_without_enough_bets_is_never_chosen():
    b = early.bets(matches(), np.full(400, .5), "b365", "open", -1)
    assert early.lower(b.head(10)) == -np.inf and np.isfinite(early.lower(b))


def test_others_needs_two_houses():
    d = pd.DataFrame({"b365_open": [.6, .6], "lad_open": [.5, .5], "uni_open": [.7, np.nan]})
    assert early.others(d, "b365", "open").tolist() == [pytest.approx(.6), pytest.approx(np.nan, nan_ok=True)]
