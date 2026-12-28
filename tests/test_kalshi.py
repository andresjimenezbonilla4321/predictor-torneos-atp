"""Precios de Kalshi: nada posterior al inicio, emparejamiento con nuestros partidos y previas de Challenger."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clv  # noqa: E402
import kalshi  # noqa: E402
import simulator  # noqa: E402
from kalshi import compact, futures_results, load_events, match_events, qualifying_results, quotes, same_player, tokens  # noqa: E402


def _candle(ts, bid, ask, price=None, volume="0.00"):
    return {"end_period_ts": ts, "yes_bid": {"close": bid}, "yes_ask": {"close": ask}, "price": {"close": price}, "volume": volume}


def test_compact_drops_prices_after_the_start():
    start = 1_800_000_000
    got = compact([_candle(start - 600, "0.4000", "0.4200"), _candle(start, "0.4100", "0.4300", "0.4200", "12.00"),
                   _candle(start + 60, "0.9000", "0.9100")], start)
    assert got == [[10, 40.0, 42.0, None, 0], [0, 41.0, 43.0, 42.0, 12]]
    assert compact([{"end_period_ts": start, "yes_bid": {}, "yes_ask": {"close": "0.4200"}}], start) == [[0, None, 42.0, None, 0]]


@pytest.mark.parametrize("a, b, same", [
    ("Felix Auger-Aliassime", "Felix Auger Aliassime", True), ("Christopher O'Connell", "Christopher Oconnell", True),
    ("James Kent Trotter", "James Trotter", True), ("Zhizhen Zhang", "Zhang Zhizhen", True),
    ("Roberto Carballes Baena", "Roberto Carballes", True), ("Taro Daniel", "Daniel Evans", False),
    ("Juan Manuel La Serna", "Juan Manuel Cerundolo", False), ("Alexander Shevchenko", "Alexander Zverev", False)])
def test_same_player(a, b, same):
    assert (same_player(tokens(a), tokens(b)) > 0) == same == (same_player(tokens(b), tokens(a)) > 0)


def _matches():
    rows = [("2026-1", 20260105, "R32", 0, "Ana Uno", 1, "Luz Dos", 2), ("2026-1", 20260105, "R32", 0, "Eva Tres", 3, "Sol Cuatro", 4),
            ("2026-2", 20260112, "R32", 0, "Luz Dos", 2, "Ana Uno", 1), ("2026-2", 20260112, "Q1", 1, "Eva Tres", 3, "Ana Uno", 1)]
    m = pd.DataFrame(rows, columns=["tourney_id", "tourney_date", "round", "is_qualifying", "winner_name", "winner_id", "loser_name",
                                    "loser_id"])
    for c, v in {"tourney_name": "Lugo CH", "surface": "Clay", "tourney_level": "C", "best_of": 3,
                 "level_source": "challenger_qual"}.items():
        m[c] = v
    for s in ("winner", "loser"):
        m[f"{s}_hand"], m[f"{s}_ht"], m[f"{s}_ioc"] = "R", 180.0, "ESP"
    return m


def _event(start, a, b, target, rnd="Round Of 32", tournament="ATP Challenger Lugo"):
    return {"event_ticker": f"E-{a}-{b}-{start}", "tour": "challenger", "start": pd.Timestamp(start), "player_A": a, "player_B": b,
            "target": target, "round": rnd, "qualifying": rnd.startswith("Qual"), "tournament": tournament}


def test_match_events_picks_the_right_meeting():
    m = _matches().assign(tourney_date=lambda d: pd.to_datetime(d["tourney_date"].astype(str)))
    e = pd.DataFrame([_event("2026-01-06 10:00", "Luz Dos", "Ana Uno", 0), _event("2026-01-13 10:00", "Luz Dos", "Ana Uno", 1),
                      _event("2026-01-12 09:00", "Ana Uno", "Eva Tres", 0, "Qualification Round 1"),
                      _event("2026-01-13 10:00", "Luz Dos", "Eva Tres", 1), _event("2026-03-13 10:00", "Luz Dos", "Ana Uno", 1)])
    assert match_events(e, m).tolist() == [0, 2, 3, -1, -1]


def test_qualifying_results_only_add_missing_matches():
    e = pd.DataFrame([_event("2026-01-05 10:00", "Eva Tres", "Sol Cuatro", 1), _event("2026-01-13 10:00", "Luz Dos", "Ana Uno", 1),
                      _event("2026-01-12 09:00", "Ana Uno", "Eva Tres", 0, "Qualification Round 1"),       # ya está
                      _event("2026-01-04 09:00", "Rio Nueva", "Sol Cuatro", 0, "Qualification Round 1"),   # falta
                      _event("2026-01-11 09:00", "Sol Cuatro", "Rio Nueva", 1, "Qualification Final"),     # falta, torneo siguiente
                      _event("2026-01-04 09:00", "Sol Cuatro", "Rio Nueva", 1, "Qualification Final", "ATP Challenger Otro")])
    x = qualifying_results(_matches(), e)
    assert x[["tourney_id", "tourney_date", "round"]].values.tolist() == [["2026-1", 20260105, "Q1"], ["2026-2", 20260112, "Q2"]]
    assert x["winner_id"].tolist() == [4, 4] and x["loser_id"].nunique() == 1 and x["loser_id"].iloc[0] > kalshi.NEW_PLAYER


def test_futures_results():
    old = _matches().assign(tourney_name="M25 Maringa", tourney_level="25", level_source="futures", surface="clay")
    players = pd.DataFrame({"player_id": [7, 8, 9], "name_first": ["Leo", "Paz", "Paz"], "name_last": ["Cinco", "Seis", "Seis"]})
    e = pd.DataFrame([_event("2026-01-13 10:00", "Luz Dos", "Ana Uno", 1, "Round of 32", "M15 Maringá"),           # ya está
                      _event("2026-01-19 10:00", "Eva Tres", "Ana Uno", 1, "Round of 32", "M15 Maringá"),          # lunes: previa
                      _event("2026-01-20 10:00", "Luz Dos", "Leo Cinco", 0, "Round of 32", "M15 Maringá"),
                      _event("2026-01-26 01:00", "Paz Seis", "Ana Uno", 0, "Final", "M15 Otro Sitio")])            # domingo, hora local
    x = futures_results(old, old, players, e)
    assert x[["tourney_date", "round", "tourney_level"]].values.tolist() == [[20260119, "R32", "15"], [20260119, "F", "15"]]
    assert x["winner_id"].tolist() == [7, 1] and x["loser_id"].iloc[0] == 2 and x["loser_id"].iloc[1] > kalshi.NEW_PLAYER
    assert x["surface"].iloc[0] == "Clay" and pd.isna(x["surface"].iloc[1]) and set(x["level_source"]) == {"futures"}


def _write(tmp_path, monkeypatch):
    monkeypatch.setattr(kalshi, "DIR", tmp_path)
    s, rows, cards = kalshi.SERIES["atp"], [], []
    for name, start, result in (("A", "2026-05-01T10:00:00Z", "yes"), ("B", "2026-05-01T12:00:00Z", "scalar"),
                                ("C", "2026-06-09T10:00:00Z", "no")):
        event = f"{s}-{name}"
        for side, res in ((1, result), (2, {"yes": "no", "no": "yes"}.get(result, result))):
            rows.append({"ticker": f"{event}-{side}", "event_ticker": event, "yes_sub_title": f"J{side}",
                         "open_time": "2026-04-30T10:00:00Z", "close_time": start, "result": res, "volume_fp": "10.00"})
        cards.append({"event_ticker": event, "start": start, "end": start, "round": "Final", "tournament": "T", "tour": "ATP",
                      "updated": start})
    pd.DataFrame(rows).to_csv(tmp_path / "markets.csv.gz", index=False)
    pd.DataFrame(cards).to_csv(tmp_path / "matches.csv.gz", index=False)
    prices = [[300, None, 44.0, None, 0], [90, 40.0, 44.0, None, 5], [20, 50.0, 51.0, 50.0, 7], [0, 0.0, 100.0, None, 0]]
    (tmp_path / "prices_atp.jsonl").write_text(json.dumps({"event": f"{s}-A", "ticker": f"{s}-A-1", "prices": prices}) + "\n")


def test_load_events_closes_the_reserve_and_drops_unplayed(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    e = load_events()
    assert e["event_ticker"].str[-1].tolist() == ["A"] and e["target"].tolist() == [1]
    assert load_events(open_reserve=True)["event_ticker"].str[-1].tolist() == ["A", "C"]


def test_quotes_use_the_last_price_before_the_limit(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    e = load_events()
    assert quotes(e, 5)[["bid", "ask", "minutes", "traded"]].iloc[0].tolist() == [50, 51, 20, 12]
    assert quotes(e, 60)[["bid", "ask", "minutes", "traded"]].iloc[0].tolist() == [40, 44, 90, 5]
    assert np.isnan(quotes(e, 0)["bid"].iloc[0])            # libro vacío justo al empezar: no hay precio
    assert np.isnan(quotes(e, 500)["bid"].iloc[0])
    assert np.isnan(quotes(e, 200)["bid"].iloc[0])          # sin precio en uno de los lados


def test_interrupted_download_can_continue(tmp_path, monkeypatch):
    _write(tmp_path, monkeypatch)
    path = tmp_path / "prices_atp.jsonl"
    path.write_text(path.read_text() + '{"event":"KXATPMATCH-C","ticker":"KX')          # línea a medias
    assert len(kalshi._lines("atp")) == 1

    class Api:
        def get(self, url):
            return {"candlesticks": [_candle(0, "0.4000", "0.4200")]}
    todo = kalshi.pending_prices(kalshi._read("markets.csv.gz"), kalshi._read("matches.csv.gz"))
    assert todo["event_ticker"].str[-1].tolist() == ["B", "C"]                             # primero lo anterior a la reserva
    assert kalshi.download_prices(Api(), todo, pd.Timestamp("2026-12-01", tz="UTC")) == 2
    assert len(kalshi._lines("atp")) == 3


def test_opening_waits_for_a_real_price_and_free_players():
    prices = [[700, 4.0, 96.0, None, 0], [600, 40.0, 44.0, None, 0], [500, 41.0, 43.0, None, 0], [90, 41.0, 50.0, None, 0],
              [30, 42.0, 43.0, None, 0]]
    assert clv.opening(prices) == 600                       # el primero tiene un diferencial de 92 centavos
    assert clv.opening(prices, free=550) == 550             # antes, un jugador seguía en su partido anterior
    assert clv.opening(prices, hold=120) == 480             # dos horas seguidas con buen precio
    assert clv.opening(prices, free=80) is None             # a 80 minutos el diferencial es de 9; a 30 ya es tarde
    assert clv.price_at(prices, 599)[1:3] == [40.0, 44.0] and clv.price_at(prices, 701) is None


def test_expected_close_only_uses_past_months():
    r = np.random.default_rng(0)
    d = pd.DataFrame({"open": r.uniform(.2, .8, 400), "net": r.normal(size=400), "month": np.repeat([1, 2], 200)})
    d["close"] = clv.sigmoid(.8 * clv.logit(d["open"]) + .2 * d["net"])
    p = clv.expected_close(d)
    assert np.isnan(p[:200]).all() and np.allclose(p[200:], d["close"][200:])
    changed = d.assign(close=np.where(d["month"] == 2, .5, d["close"]))
    assert np.allclose(clv.expected_close(changed)[200:], p[200:])


def test_bets_pay_spread_and_fee():
    d = pd.DataFrame({"cost_a": [.52], "cost_b": [.50], "close": [.60], "target": [1]})
    b = clv.bets(d, np.array([.60]))
    assert len(b) == 1 and np.isclose(b["cost"].iloc[0], .52 + .07 * .52 * .48)
    assert np.isclose(b["clv"].iloc[0], .60 / b["cost"].iloc[0] - 1) and np.isclose(b["roi"].iloc[0], 1 / b["cost"].iloc[0] - 1)
    assert clv.bets(d, np.array([.51])).empty               # con costes, ningún lado compensa


def test_simulator_limit_price_covers_the_fee():
    limit = simulator.limit_price(np.array([.60, .05, np.nan]))
    assert np.allclose(limit, [.58, .04, 0])                # 0,58 + 0,017 cabe en 0,60; 0,59 + 0,017 ya no
    assert limit[0] + clv.fee(limit[0]) < .60 <= limit[0] + .01 + clv.fee(limit[0] + .01)


def test_simulator_only_buys_what_was_traded_at_our_price():
    prices = [[200, 40.0, 42.0, 41.0, 7], [150, 40.0, 42.0, 42.0, 30], [130, 44.0, 46.0, 46.0, 500], [110, 40.0, 42.0, 41.0, 9]]
    assert simulator.filled(prices, 155, .43, True) == 30   # ni lo anterior, ni lo más caro, ni lo de después de 30 minutos
    assert simulator.filled(prices, 155, .43, False) == 0   # apostar por B a ese precio costaba 58
    assert simulator.filled(prices, 155, .58, False) == 530
    o = pd.DataFrame({"event_ticker": ["x"], "minute": [156], "limit": [.43], "ask": [.42], "side_a": [True]})
    done = simulator.execute(o, {"x": prices})
    assert done["contracts"].tolist() == [30] and done["price"].tolist() == [.42]


def test_simulator_adds_costs_and_groups_by_tournament():
    o = pd.DataFrame({"price": [.50, .50], "open": [.49, .51], "side_a": [True, False], "contracts": [100, 50], "final": [.55, .55],
                      "payout": [1.0, 0.0], "tourney_id": ["a", "b"]})
    free, spread, real = simulator.summary(o, False, False), simulator.summary(o, True, False), simulator.summary(o)
    assert np.isclose(free["stake"], 49 + 24.5) and np.isclose(spread["stake"], 75) and np.isclose(real["stake"], 75 + 150 * .0175)
    assert np.isclose(real["profit"], 100 - real["stake"]) and free["clv"][0] > spread["clv"][0] > real["clv"][0]
