"""Precios por casa: orientación de las cuotas, comisión, reserva final y umbral."""
import numpy as np
import pandas as pd
import pytest

from predictor.betting import bookmakers


def _raw():
    """Tres partidos con el formato de tennis-data (ganador primero). El último es de la reserva final."""
    return pd.DataFrame({"Date": ["2026-05-01", "2026-05-02", "2026-06-09"], "Winner": ["Sinner J.", "Alcaraz C.", "Uno A."],
                         "Loser": ["Alcaraz C.", "Zverev A.", "Dos B."], "B365W": [1.5, 1.4, 2.0], "B365L": [2.6, 3.0, 1.8],
                         "MaxW": [1.6, "", 2.1], "MaxL": [2.8, 3.2, 1.9], "BFEW": [1.6, 1.5, 2.1], "BFEL": [2.8, 3.1, 1.9]})


def test_prices_follow_the_player_not_the_winner():
    o = bookmakers.tidy(_raw())
    assert len(o) == 2                                                    # la reserva no se carga
    assert o["k1"].tolist() == ["alcaraz_c", "alcaraz_c"] and o["p1_won"].tolist() == [0, 1]
    assert o["B365_1"].tolist() == [2.6, 1.4] and o["B365_2"].tolist() == [1.5, 3.0]
    assert o["Max_1"].tolist()[0] == 2.8 and pd.isna(o.at[1, "Max_1"])    # sin los dos precios no hay precio
    assert o["BFE_1"].tolist() == pytest.approx([1 + 1.8 * 0.95, 1 + 0.5 * 0.95])
    assert o["PS_1"].isna().all()                                         # casa que no viene en el archivo
    assert o["p1_book"].iloc[0] < 0.5 < o["p1_book"].iloc[1]


def _matches(n=400, p=0.5, odds=2.2):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"tourney_id": np.arange(n) // 10, "Date": pd.Timestamp("2025-01-01"), "target": rng.integers(0, 2, n),
                         "is_retirement": 0, "p_pinnacle": 0.5, "p": p, "Max_A": odds, "Max_B": 1.7})


def test_bets_only_where_there_is_value():
    d = _matches().iloc[:4].assign(target=[1, 0, 1, 0], p=[0.5, 0.5, 0.3, 0.45])
    b = bookmakers.bets(d, "Max", "p")
    assert b["odds"].tolist() == [2.2, 2.2, 1.7]                          # 0,5 × 2,2 > 1; 0,7 × 1,7 > 1; 0,45 × 2,2 no llega
    assert b["profit"].tolist() == pytest.approx([1.2, -1, -1])
    assert b["edge"].tolist() == pytest.approx([0.1, 0.1, -0.15])
    assert len(bookmakers.bets(d, "Max")) == 8                            # sin modelo, a los dos


def test_threshold_needs_profit_and_price():
    good = bookmakers.bets(_matches().assign(target=1), "Max", "p")
    assert bookmakers.passes(good)
    assert not bookmakers.passes(good.assign(edge=good["edge"] - 0.2))    # gana, pero pagando peor que Pinnacle
    assert not bookmakers.passes(good.assign(edge=np.nan))
    assert not bookmakers.passes(bookmakers.bets(_matches(odds=2.02), "Max", "p"))
