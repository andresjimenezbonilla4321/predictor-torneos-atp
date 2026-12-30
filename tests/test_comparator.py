"""El comparador de cuotas (P-01 y P-02): qué casa paga más y qué se cobra de verdad."""
import numpy as np
import pytest

from predictor.betting.comparator import compare, margin, paid, read_odds

NAN = np.nan


def test_compare_finds_the_best_house_for_each_player():
    d = compare({"uno": (1.80, 2.00), "dos": (1.90, 1.90), "tres": (1.90, 1.95)})
    assert d["where"].tolist() == [["dos", "tres"], ["uno"]]               # los empates salen todos
    assert d["best"].tolist() == [1.90, 2.00] and d["worst"].tolist() == [1.80, 1.90]
    assert d["mean"].tolist() == pytest.approx([1.8667, 1.95], abs=1e-4)


def test_houses_without_both_prices_do_not_count():
    d = compare({"uno": (1.80, 2.00), "a medias": (9.0, NAN), "vacía": (None, None), "imposible": (1.0, 50.0)})
    assert d["houses"].tolist() == [1, 1] and d["best"].tolist() == [1.80, 2.00]
    assert compare({"a medias": (9.0, NAN)}) is None and compare({}) is None


def test_margin():
    assert margin(2.0, 2.0) == pytest.approx(0) and margin(1.9, 1.9) == pytest.approx(.05)
    assert margin(2.2, 2.2) < 0


def test_paid_is_what_the_chosen_house_gives_later():
    look = np.array([[[2.0, 1.8], [2.1, 1.7]], [[2.0, 1.8], [NAN, NAN]]])       # partido, casa, lado
    pay = np.array([[[2.5, 1.8], [2.0, 1.9]], [[NAN, NAN], [3.0, 3.0]]])
    assert paid(look, pay)[0].tolist() == [2.0, 1.8]       # se eligió antes de ver la subida de la otra casa
    assert np.isnan(paid(look, pay)[1]).all()              # la elegida la quitó: no se cambia de casa después


def test_odds_can_be_written_with_a_dot_or_a_comma():
    assert read_odds("1.55") == read_odds("1,55") == read_odds(" 1,55 ") == 1.55 and read_odds("2") == 2
    assert all(np.isnan(read_odds(x)) for x in ("", None, "abc", "1", "0,5", "nan", "inf", "1.500,00"))
