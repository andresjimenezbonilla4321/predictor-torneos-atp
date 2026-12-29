"""Órdenes en espera (K-09): el precio de la orden, cuándo se da por cumplida y cuánto se gana."""
import numpy as np
import pandas as pd
import pytest

from predictor.betting.clv import CLOSE, fee
from predictor.betting.resting_orders import bought, limit_price, rest, summary


def match(**changes):
    """Un partido con A a 50 centavos de compra y 54 de venta, desde 300 minutos antes de empezar."""
    x = {"event_ticker": "E1", "tour": "challenger", "tourney_id": "T1", "start": pd.Timestamp("2026-02-01"), "minute": 300,
         "cost_a": 0.54, "cost_b": 0.50, "close": 0.56, "payout": 1.0}
    return pd.DataFrame([{**x, **changes}])


def test_limit_is_below_the_estimate_and_never_crosses():
    assert limit_price(0.60, 0.70, 0.06) == 54
    assert limit_price(0.60, 0.52, 0.02) == 51                         # la venta está más barata: se queda un centavo por debajo


def test_only_worse_prices_for_the_seller_fill_the_order():
    prices = [[200, 0, 0, 47, 10], [150, 0, 0, 48, 20], [100, 0, 0, 49, 40]]
    assert bought(prices, 299, 48, True) == 10                         # al mismo precio, otros iban delante
    assert bought(prices, 299, 48, True, strict=False) == 30
    assert bought(prices, 299, 52, False) == 40                        # B a menos de 52 es A a más de 48


def test_trades_before_the_order_or_after_it_is_cancelled_do_not_count():
    prices = [[300, 0, 0, 10, 5], [299, 0, 0, 10, 7], [CLOSE, 0, 0, 10, 11], [CLOSE - 1, 0, 0, 10, 13], [50, 0, 0, None, 99]]
    assert bought(prices, 299, 48, True) == 11
    assert bought(prices, 299, 48, True, until=60) == 0


def test_profit_uses_the_limit_and_the_fee_of_each_tour():
    prices = {"E1": [[100, 0, 0, 40, 500]]}
    o = rest(match(), np.array([0.54]), prices, 0.06)
    assert len(o) == 1 and o.at[0, "stake"] == pytest.approx(100 * 0.48)
    assert o.at[0, "profit"] == pytest.approx(100 * 0.52) and o.at[0, "clv"] == pytest.approx(100 * 0.08)
    atp = rest(match(tour="atp"), np.array([0.54]), prices, 0.06)
    assert atp.at[0, "stake"] == pytest.approx(100 * (0.48 + 0.25 * fee(0.48)))


def test_side_b_is_the_mirror_of_side_a():
    a = rest(match(), np.array([0.54]), {"E1": [[100, 0, 0, 40, 30]]}, 0.06)
    b = rest(match(cost_a=0.50, cost_b=0.54, close=0.44, payout=0.0), np.array([0.46]), {"E1": [[100, 0, 0, 60, 30]]}, 0.06)
    assert np.allclose(a[["stake", "clv", "profit"]], b[["stake", "clv", "profit"]])


def test_without_an_estimate_there_is_no_order():
    assert rest(match(), np.array([np.nan]), {"E1": [[100, 0, 0, 5, 500]]}, 0.06).empty


def test_summary_weights_change_the_money_not_the_count():
    o = pd.DataFrame({"tourney_id": ["a", "b"], "stake": [10.0, 10.0], "clv": [1.0, -1.0], "profit": [2.0, 0.0]})
    assert summary(o)[2][0] == pytest.approx(0) and summary(o)[3][0] == pytest.approx(0.1)
    n, stake, clv, roi = summary(o.assign(weight=[1.0, 0.0]))
    assert n == 2 and stake == 10 and clv[0] == pytest.approx(0.1) and roi[0] == pytest.approx(0.2)
