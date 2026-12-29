"""Cuotas de bwin España: nada posterior al inicio ni de la reserva, precio en vigor en cada momento y señales de V-05."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import oddspapi  # noqa: E402
import spain  # noqa: E402
from common import RESERVE_START  # noqa: E402
from oddspapi import FIRST_SET, WINNER  # noqa: E402


def _fixture(i, start, name="ATP Rome, Italy Men Singles", tour="ATP", status=2):
    return {"fixtureId": i, "categoryName": tour, "tournamentName": name, "participant1Name": "Sinner, Jannik", "statusId": status,
            "participant2Name": "Alcaraz, Carlos", "startTime": start, "trueStartTime": None}


def test_windows_never_reach_the_reserve():
    w = list(oddspapi.windows(end="2026-12-31"))
    assert w[0][0] == pd.Timestamp(oddspapi.FIRST_DATE) and w[-1][1] == pd.Timestamp(RESERVE_START)
    assert all(a[1] == b[0] for a, b in zip(w, w[1:])) and max(b - a for a, b in w) < pd.Timedelta(days=10)


def test_fixtures_keep_only_finished_singles_before_the_reserve():
    d = oddspapi.tidy_fixtures([_fixture("ok", "2026-05-10T10:00:00.000Z"), _fixture("reserva", "2026-06-09T10:00:00.000Z"),
                                _fixture("dobles", "2026-05-10T10:00:00.000Z", "ATP Rome, Italy Men Doubles"),
                                _fixture("wta", "2026-05-10T10:00:00.000Z", tour="WTA"),
                                _fixture("por jugar", "2026-05-10T10:00:00.000Z", status=0)])
    assert d["id"].tolist() == ["ok"] and d.at[0, "player_A"] == "Jannik Sinner"


def test_compact_drops_prices_after_the_start():
    e = lambda t, price, active=True: {"createdAt": f"2026-05-10T{t}:00.000Z", "price": price, "active": active}
    answer = {"bookmakers": {"bwin.es": {"markets": {WINNER: {"outcomes": {
        "121": {"players": {"0": [e("10:05", 9.0), e("09:30", 1.8, False), e("08:00", 1.9)]}},
        "122": {"players": {"0": [e("10:05", 1.01)]}}}}}}}}
    assert oddspapi.compact(answer, pd.Timestamp("2026-05-10 10:00")) == {"bwin.es": {WINNER: {"121": [[120.0, 1.9, 1], [30.0, 1.8, 0]]}}}
    assert oddspapi.compact(None, pd.Timestamp("2026-05-10")) == {}


def test_key_is_never_shown_in_errors(monkeypatch):
    def fail(req, timeout):
        raise oddspapi.urllib.error.URLError(req.full_url)
    monkeypatch.setattr(oddspapi.urllib.request, "urlopen", fail)
    monkeypatch.setattr(oddspapi.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError) as e:
        oddspapi.Client("secreta").get("account")
    assert "secreta" not in str(e.value) and e.value.__suppress_context__


def test_price_at_uses_the_last_one_seen_and_respects_closed_markets():
    quotes = [[120, 1.9, 1], [40, 2.0, 1], [20, 2.5, 0]]
    assert spain.price_at(quotes, 30) == (2.0, 10)
    assert spain.price_at(quotes, 40) == (2.0, 0)
    assert np.isnan(spain.price_at(quotes, 200)[0])                       # todavía no había precio
    assert np.isnan(spain.price_at(quotes, 10)[0])                        # cerrado
    assert np.isnan(spain.price_at(None, 10)[0])


def _book(a, b, sides=("121", "122")):
    return {WINNER: {sides[0]: a, sides[1]: b}}


def _matches(n):
    return pd.DataFrame({"id": [f"m{i}" for i in range(n)], "tourney_id": np.arange(n) // 2, "tour": "ATP",
                         "start": pd.Timestamp("2026-05-01"), "is_retirement": 0, "target": 1.0, "set_A": 0.0, "p_A": 0.6, "set_p_A": 0.5})


def test_model_bets_only_where_the_price_is_worth_it():
    d = _matches(3).assign(p_A=[0.6, 0.5, 0.2])
    prices = {i: {"bwin.es": _book([[100, 1.8, 1], [10, 9.0, 1]], [[100, 2.0, 1]]),
                  "pinnacle": _book([[5, 2.0, 1]], [[5, 2.0, 1]])} for i in d["id"]}
    s = spain.snapshot(d, prices, WINNER)
    assert s["odds_A"].tolist() == [1.8] * 3 and s["age"].tolist() == [70.0] * 3        # el 9,0 llegó más tarde
    assert s["close"].tolist() == pytest.approx([0.5] * 3)
    b = spain.model_bets(d, WINNER, s)
    assert b["odds"].tolist() == [1.8, 2.0] and b["profit"].tolist() == pytest.approx([0.8, -1])    # 0,6 × 1,8 y 0,8 × 2
    assert b["edge"].tolist() == pytest.approx([-0.1, 0.0])


def test_sharp_bets_wait_until_the_price_holds():
    d = _matches(4)
    sharp = _book([[600, 2.0, 1]], [[600, 2.0, 1]])                       # justa: 50 %
    bwin = {"m0": [[500, 1.8, 1], [300, 2.2, 1], [100, 2.4, 1]],          # vale la primera vez, no la mejor
            "m1": [[500, 1.8, 1], [300, 2.2, 1], [297, 1.8, 1]],          # dura 3 minutos
            "m2": [[500, 1.8, 1], [20, 2.4, 1]],                          # llega tarde
            "m3": [[500, 2.2, 1]]}                                        # sin Pinnacle
    prices = {i: {"bwin.es": _book(q, [[500, 1.9, 1]])} | ({} if i == "m3" else {"pinnacle": sharp}) for i, q in bwin.items()}
    b = spain.sharp_bets(d, prices, WINNER, spain.snapshot(d, prices, WINNER)["close"])
    assert b.index.tolist() == [0] and b.at[0, "odds"] == 2.2 and b.at[0, "t"] == 300
    assert b.at[0, "profit"] == pytest.approx(1.2) and b.at[0, "edge"] == pytest.approx(0.1)


def test_orient_follows_the_first_player():
    d = pd.DataFrame({"player_A": ["Jannik Sinner", "Carlos Alcaraz"], "winner_name": "Jannik Sinner", "loser_name": "Carlos Alcaraz",
                      "p_w": 0.7, "set_if_w": 0.8, "set_if_l": 0.9, "set_w": [1, -1], "score": ["7-5 3-6 6-4", "3-2 RET"],
                      "best_of": 3, "is_retirement": [0, 1]})
    o = spain.orient(d)
    p_set = 0.7 * 0.8 + 0.3 * 0.1
    assert o["target"].tolist() == [1, 0] and o["p_A"].tolist() == pytest.approx([0.7, 0.3])
    assert o["set_p_A"].tolist() == pytest.approx([p_set, 1 - p_set])
    assert o.at[0, "set_A"] == 1 and np.isnan(o.at[1, "set_A"])           # el primer set no se terminó: se devuelve
    assert o.loc[0, list(spain.A_SET)].tolist() == [1, 1] and o.loc[1, list(spain.A_SET)].isna().all()
    assert o.loc[0, list(spain.LINES)].tolist() == [1] * 6 + [0] * 2 and o.loc[1, list(spain.LINES)].isna().all()      # 12 juegos
    prices = {i: {"bwin.es": {FIRST_SET: {"123": [[60, 2.0, 1]], "124": [[60, 1.7, 1]]}}} for i in ("m0", "m1")}
    d2 = _matches(2).assign(set_A=o["set_A"], set_p_A=0.6)
    assert len(spain.model_bets(d2, FIRST_SET, spain.snapshot(d2, prices, FIRST_SET))) == 1


def test_winning_a_set_is_compared_with_the_set_handicap():
    d = _matches(2).assign(best_of=[3, 5], **{spain.A_SET[0]: 1.0, spain.A_SET[1]: 0.0})
    bwin = {"12245": {"12245": [[500, 1.3, 1]], "12246": [[500, 3.0, 1]]}, "12247": {"12247": [[500, 2.2, 1]], "12248": [[500, 1.5, 1]]}}
    pin = {"12241": {"12241": [[500, 1.25, 1]], "12242": [[500, 4.2, 1]]}, "12239": {"12240": [[500, 2.0, 1]], "12239": [[500, 2.0, 1]]}}
    b = spain.more_bets(d, {i: {"bwin.es": bwin, "pinnacle": pin} for i in d["id"]}, spain.A_SET)
    assert b.index.tolist() == [0, 0] and sorted(b["odds"]) == [1.3, 2.2]                       # al mejor de 5 no se apuesta
    assert dict(zip(b["odds"], b["profit"])) == pytest.approx({1.3: 0.3, 2.2: -1})


def test_games_lines_give_one_bet_per_match():
    d = _matches(1).assign(best_of=3, **{name: 1.0 for name in spain.LINES})
    book = lambda t, over: {"12267": {"12267": [[t, over, 1]], "12268": [[t, 1.6, 1]]},
                            "12271": {"12271": [[300, 2.3, 1]], "12272": [[300, 1.6, 1]]}}
    pin = {m: {m: [[600, 2.0, 1]], str(int(m) + 1): [[600, 2.0, 1]]} for m in ("12267", "12271")}
    b = spain.more_bets(d, {"m0": {"bwin.es": book(500, 2.1), "pinnacle": pin}}, tuple(spain.LINES))
    assert b["odds"].tolist() == [2.1] and b["t"].tolist() == [500]


def test_opening_bets_need_an_early_price():
    d = _matches(2)
    prices = {"m0": {"bwin.es": _book([[600, 2.0, 1], [597, 1.9, 1], [50, 3.0, 1]], [[600, 1.7, 1]])},
              "m1": {"bwin.es": _book([[100, 2.0, 1]], [[100, 1.7, 1]])}}                       # sale a menos de 3 horas
    b = spain.opening_bets(d, prices, pd.Series(0.5, d.index))
    assert b.index.tolist() == [0] and b["odds"].tolist() == [1.9]


def test_threshold_needs_profit_and_a_better_price():
    rng = np.random.default_rng(0)
    b = pd.DataFrame({"tourney": np.arange(4000) // 40, "profit": rng.normal(0.2, 1, 4000), "edge": rng.normal(0.03, 0.01, 4000),
                      "retired": False})
    assert spain.passes(b)
    assert not spain.passes(b.assign(edge=-b["edge"]))
    assert not spain.passes(b.assign(profit=b["profit"] - 0.2))
    assert not spain.passes(b.assign(edge=np.nan))


def test_download_asks_only_for_what_is_missing(tmp_path):
    import gzip
    import json

    import oddspapi
    path = tmp_path / "p.gz"
    lines = [{"id": "a", "houses": {"bwin.es": {"121": {}}}}, {"id": "b", "asked": list(oddspapi.HOUSES[:3]), "houses": {}},
             {"id": "a", "asked": ["betway.es", "leovegas.es", "winamax.es"], "houses": {"betway.es": {"123": {}}}}]
    path.write_bytes(b"".join(gzip.compress((json.dumps(r) + "\n").encode()) for r in lines))
    assert oddspapi.load_prices(path) == {"a": {"bwin.es": {"121": {}}, "betway.es": {"123": {}}}, "b": {}}
    todo = oddspapi.pending(["a", "b", "c"], oddspapi.read_lines(path))
    assert todo[0] == ("c", ["bwin.es", "pinnacle", "betway.es"])                               # lo de V-05 va delante
    assert sorted(todo[1:]) == [("b", ["leovegas.es", "winamax.es", "codere.es"]), ("c", ["leovegas.es", "winamax.es", "codere.es"])]


def test_best_price_picks_the_house_that_pays_more_and_holds():
    import best_price
    d = _matches(3)
    pin = _book([[900, 2.0, 1]], [[900, 2.0, 1]])
    prices = {"m0": {"pinnacle": pin, "bwin.es": _book([[800, 2.05, 1]], [[800, 1.7, 1]]),
                     "betway.es": _book([[700, 2.2, 1]], [[700, 1.6, 1]])},
              "m1": {"pinnacle": pin, "bwin.es": _book([[600, 2.1, 1]], [[600, 1.7, 1]]),
                     "leovegas.es": _book([[600, 2.5, 1], [597, 1.9, 1]], [[600, 1.6, 1]])},              # el mejor precio no aguanta
              "m2": {"bwin.es": _book([[600, 9.0, 1]], [[600, 9.0, 1]])}}                                 # sin Pinnacle no hay referencia
    b = best_price.best_bets(d, prices, WINNER, pd.Series(0.5, d.index))
    assert b["house"].tolist() == ["bwin.es", "bwin.es"] and b["odds"].tolist() == [2.05, 2.1] and b["t"].tolist() == [800, 597]
    assert b["after_60"].tolist() == [1, 1] and b["value"].tolist() == pytest.approx([1.025, 1.05])


def test_best_price_with_one_house_is_the_pinnacle_signal():
    import best_price
    r = np.random.default_rng(3)
    d = _matches(40)

    def side(low, high):
        t = np.sort(r.uniform(1, 2000, 12))[::-1]
        return [[float(a), float(q), int(r.random() > 0.1)] for a, q in zip(t, r.uniform(low, high, 12))]

    prices = {i: {"pinnacle": _book(side(1.8, 2.1), side(1.8, 2.1)), "bwin.es": _book(side(1.5, 2.0), side(1.5, 2.0))} for i in d["id"]}
    close = spain.snapshot(d, prices, WINNER)["close"]
    a, b = spain.sharp_bets(d, prices, WINNER, close), best_price.best_bets(d, prices, WINNER, close)
    assert len(a) > 5
    pd.testing.assert_frame_equal(a[["odds", "profit", "edge", "t"]], b[["odds", "profit", "edge", "t"]])
