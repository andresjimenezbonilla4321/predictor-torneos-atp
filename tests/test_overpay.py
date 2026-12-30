"""La pantalla de cuotas: qué se pide, qué se guarda y cuándo se avisa. Con respuestas inventadas: no consulta nada."""
import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from predictor.betting import overpay, paper, paper_report
from predictor.markets import upcoming

NOW = pd.Timestamp("2027-01-04 10:00")


def fixture(i, a="Sinner, Jannik", b="Auger-Aliassime, Felix", tour="ATP", name="ATP Brisbane, Australia Men Singles", t=1, hours=20,
            status=0):
    return {"fixtureId": i, "categoryName": tour, "tournamentName": name, "tournamentId": t, "statusId": status,
            "participant1Name": a, "participant2Name": b, "startTime": f"{NOW + pd.Timedelta(hours=hours):%Y-%m-%dT%H:%M:%S}.000Z"}


def odds(i, house, a, b, **market):
    side = lambda q: {"players": {"0": {"active": True, "price": q, "changedAt": "2027-01-04T09:00:00Z"}}}
    return {"fixtureId": i, "bookmakerOdds": {house: {"bookmakerIsActive": True, "suspended": False, "markets": {
        "121": {"marketActive": True, "outcomes": {"121": side(a), "122": side(b)}} | market}}}}


class Web:
    """OddsPapi de mentira: apunta lo que se le pide."""

    def __init__(self, fixtures, prices, used=10, limit=250):
        self.fixtures, self.prices, self.used, self.limit, self.asked = fixtures, prices, used, limit, []

    def get(self, path, **q):
        if path == "account":
            return {"subscriptions": [{"request_count": self.used, "request_limit": self.limit}]}
        self.used += 1
        self.asked.append((path, q.get("bookmaker"), q.get("tournamentIds")))
        return self.fixtures if path == "fixtures" else [odds(i, q["bookmaker"], *p[q["bookmaker"]])
                                                         for i, p in self.prices.items() if q["bookmaker"] in p]


class Net:
    """El predictor justo para esta pantalla: tres jugadores y una red que siempre dice lo mismo."""
    names = {1: "Jannik Sinner", 2: "Felix Auger Aliassime", 3: "Alexander Shevchenko"}
    day = 100
    elo = {"last_day": dict.fromkeys(names, 90), "gen_r": dict.fromkeys(names, 1500.), "gen_n": dict.fromkeys(names, 50)}

    def name(self, p):
        return self.names[p]

    def pairs_proba(self, pairs, surface, best_of, is_main):
        return np.full(len(pairs), .5)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(upcoming, "DIR", tmp_path)


def test_download_asks_five_tournaments_at_a_time_and_saves():
    games = [fixture(f"g{t}", tour="ATP" if t < 3 else "Challenger", t=t) for t in range(1, 8)]
    games += [fixture("doubles", name="ATP Brisbane, Australia Men Doubles"), fixture("gone", hours=-1), fixture("over", status=2)]
    web = Web(games, {"g1": {"bwin.es": (2.4, 1.6), "pinnacle": (1.95, 1.95)}})
    got = upcoming.download(web, ["bwin.es"], now=NOW)
    assert [g["id"] for g in got["games"]] == [f"g{t}" for t in range(1, 8)]
    assert web.asked[1:] == [(p, h, t) for p in ["odds-by-tournaments"] for h in ("bwin.es", "pinnacle") for t in ("1,2,3,4,5", "6,7")]
    assert len(web.asked) == upcoming.cost(2, 2) and got["used"] == 15
    assert got["prices"]["g1"]["bwin.es"][:2] == [2.4, 1.6] and upcoming.latest() == json.loads(json.dumps(got))


def test_stops_before_running_out_of_queries():
    web = Web([fixture("g")], {}, used=248)
    with pytest.raises(RuntimeError, match="Hacen falta 4 consultas y quedan 2"):
        upcoming.download(web, ["bwin.es", "bet365.es"], now=NOW)
    assert len(web.asked) == 1 and upcoming.latest() is None


def test_closed_markets_have_no_price():
    assert upcoming.winner_price(odds("g", "bwin.es", 2.4, 1.6), "bwin.es")[:2] == [2.4, 1.6]
    assert upcoming.winner_price(odds("g", "bwin.es", 2.4, 1.6, marketActive=False), "bwin.es") is None
    assert upcoming.winner_price(odds("g", "bwin.es", 2.4, None), "bwin.es") is None
    assert upcoming.winner_price({"fixtureId": "g"}, "bwin.es") is None
    assert [x["fixtureId"] for x in upcoming.fixtures_in({"fixtures": [{"fixtureId": "a"}, {"fixtureId": "b"}]})] == ["a", "b"]


def see(prices, hours=20, **kw):
    web = Web([fixture("g", hours=hours, **kw)], {"g": prices})
    return overpay.board(upcoming.download(web, ["bet365.es", "bwin.es"], now=NOW), Net(), {}, now=NOW)


def test_alert_when_one_house_is_out_of_line():
    fair = {"bet365.es": (1.9, 1.9), "pinnacle": (1.95, 1.95)}
    d, unknown = see(fair | {"bwin.es": (1.6, 2.4)})
    r = d.iloc[0]
    assert not unknown and r["alert"] and (r["house"], r["pick"], r["odds"]) == ("bwin.es", "Felix Auger-Aliassime", 2.4)
    assert r["fair"] == pytest.approx(2.0, abs=.01) and r["value"] == pytest.approx(.2, abs=.01)
    assert not see(fair | {"bwin.es": (1.9, 1.9)})[0]["alert"].any()
    assert not see(fair | {"bwin.es": (1.6, 2.4)}, hours=2)[0]["alert"].any()                # demasiado cerca del partido


def test_needs_two_other_houses():
    d, _ = see({"bwin.es": (1.6, 2.4), "pinnacle": (1.95, 1.95)})
    assert d["value"].isna().all() and d["house"].isna().all() and not d["alert"].any()


def test_pinnacle_is_never_the_house_that_pays_more():
    d, _ = see({"bet365.es": (1.9, 1.9), "bwin.es": (1.9, 1.9), "pinnacle": (1.5, 3.0)})
    assert d["house"].iloc[0] != "pinnacle"


def test_players_with_other_spellings():
    people = overpay.People(Net())
    assert people.find("Félix Auger-Aliassime") == 2 and people.find("Aleksandr Shevchenko") == 3
    assert people.find("Felix Shevchenko") is None and people.find("Nadie Conocido") is None
    d, unknown = see({"bwin.es": (1.6, 2.4)}, a="Nadie, Conocido")
    assert d.empty and unknown == ["Conocido Nadie – Felix Auger-Aliassime"]


def test_surface_comes_from_the_last_edition():
    m = pd.DataFrame([("Phan Thiet 1 CH", "C", "2026-01-19", "Hard"), ("Phan Thiet 2 CH", "C", "2025-01-19", "Clay"),
                      ("Madrid Masters", "M", "2026-04-22", "Clay"), ("Madrid CH", "C", "2026-04-01", "Hard")],
                     columns=["tourney_name", "tourney_level", "tourney_date", "surface"])
    assert overpay.surface_of("ATP Challenger Phan Thiet 3, Vietnam", "Challenger", m) == "Hard"
    assert overpay.surface_of("ATP Madrid, Spain", "ATP", m) == "Clay" and overpay.surface_of("Wimbledon", "ATP", m) == "Grass"
    assert overpay.surface_of("ATP Nueva, Spain", "ATP", m) is None


def test_united_cup_counts_as_atp_without_doubles_or_women():
    cup = dict(name="United Cup", tour="United Cup")
    web = Web([fixture("men", **cup), fixture("women", a="Swiatek, Iga", b="Gauff, Coco", **cup),
               fixture("mixed", a="Sinner J / Paolini J", **cup)],
              {i: {"bwin.es": (1.9, 1.9)} for i in ("men", "women", "mixed")})
    got = upcoming.download(web, ["bwin.es"], now=NOW)
    assert {(g["id"], g["tour"]) for g in got["games"]} == {("men", "ATP"), ("women", "ATP")}
    d, unknown = overpay.board(got, Net(), {}, now=NOW)
    assert d["id"].tolist() == ["men"] and not unknown


class Women(Net):
    names = {7: "Iga Swiatek", 8: "Coco Gauff"}
    elo = {"last_day": dict.fromkeys(names, 90), "gen_r": dict.fromkeys(names, 1500.), "gen_n": dict.fromkeys(names, 50)}

    def pairs_proba(self, pairs, surface, best_of, is_main):
        assert best_of == 3
        return np.full(len(pairs), .7 if is_main else .6)


def test_women_matches_use_their_own_network():
    who = dict(a="Swiatek, Iga", b="Gauff, Coco")
    games = [fixture("men"), fixture("cup", name="United Cup", tour="United Cup", **who),
             fixture("slam", name="Australian Open Women Singles", tour="WTA", **who),
             fixture("small", name="WTA 125K Canberra, Australia Women Singles", tour="WTA 125K", **who),
             fixture("doubles", name="WTA Brisbane, Australia Women Doubles", tour="WTA", **who)]
    got = upcoming.download(Web(games, {g["fixtureId"]: {"bwin.es": (1.9, 1.9)} for g in games}), ["bwin.es"], now=NOW)
    assert {g["id"]: (g["tour"], g["tournament"]) for g in got["games"]}["small"] == ("WTA 125", "WTA 125K Canberra, Australia")
    d, unknown = overpay.board(got, Net(), {}, now=NOW, women=Women())
    assert dict(zip(d["id"], d["net"])) == {"men": .5, "cup": .7, "slam": .7, "small": .6} and not unknown
    d, unknown = overpay.board(got, Net(), {}, now=NOW)                                 # sin datos femeninos, no salen
    assert d["id"].tolist() == ["men"] and not unknown


@pytest.mark.parametrize("tour, alert", [("WTA", True), ("WTA 125K", False)])
def test_alerts_for_women_only_in_the_main_tour(tour, alert):
    game = fixture("g", a="Swiatek, Iga", b="Gauff, Coco", tour=tour, name=f"{tour} Canberra, Australia Women Singles")
    web = Web([game], {"g": {"bet365.es": (1.9, 1.9), "pinnacle": (1.95, 1.95), "bwin.es": (1.4, 3.2)}})
    d, _ = overpay.board(upcoming.download(web, ["bet365.es", "bwin.es"], now=NOW), Net(), {}, now=NOW, women=Women())
    assert d["value"].iloc[0] > .1 and d["alert"].iloc[0] == alert


def test_surface_of_women_tournaments_ignores_the_small_ones():
    m = pd.DataFrame([("W100 Charleston SC", "100", "2026-11-01", "Hard"), ("Charleston", "P", "2026-04-01", "Clay"),
                      ("Canberra 125", "C", "2026-01-01", "Hard")], columns=["tourney_name", "tourney_level", "tourney_date", "surface"])
    assert overpay.surface_of("WTA Charleston, USA", "WTA", m) == "Clay"
    assert overpay.surface_of("WTA 125K Canberra, Australia", "WTA 125", m) == "Hard"


def test_a_silent_house_keeps_its_last_price_but_gives_no_alert():
    prices = {"bwin.es": (1.6, 2.4), "bet365.es": (1.9, 1.9), "pinnacle": (1.95, 1.95)}
    ask = lambda p, now: upcoming.download(Web([fixture("g")], {"g": p}), ["bet365.es", "bwin.es"], now=now)
    look = lambda got, now: overpay.board(got, Net(), {}, now=now)[0].iloc[0]
    assert look(ask(prices, NOW), NOW)["alert"]
    later = NOW + pd.Timedelta(hours=1)
    got = ask({h: p for h, p in prices.items() if h != "bwin.es"}, later)              # bwin no contesta
    assert look(got, later)["odds"] == 2.4 and not look(got, later)["alert"] and not upcoming.fresh(got, "g", "bwin.es")
    got = ask({h: p for h, p in prices.items() if h != "bet365.es"}, later)            # falta una de las que sirven para comparar
    assert look(got, later)["alert"]
    late = later + pd.Timedelta(hours=upcoming.MEMORY + 1)
    assert "bet365.es" not in ask({"bwin.es": (1.6, 2.4)}, late)["prices"]["g"]        # demasiado viejo para fiarse


def test_an_alert_goes_all_the_way_in_the_paper_ledger(tmp_path, monkeypatch):
    """S-03: se apunta una vez, no se puede cambiar y después se le encuentran el cierre y el resultado."""
    monkeypatch.setattr(overpay, "model_version", lambda pr: {"file": type(pr).__name__})
    who, at = dict(a="Swiatek, Iga", b="Gauff, Coco"), NOW.tz_localize("UTC").to_pydatetime()
    monkeypatch.setattr(paper, "utc_now", lambda: at)
    games = [fixture("w", name="WTA Brisbane, Australia Women Singles", tour="WTA", **who), fixture("m")]
    fair = {"bet365.es": (1.9, 1.9), "pinnacle": (1.95, 1.95)}
    models, ledger = {False: Net(), True: Women()}, paper.Ledger(tmp_path / "bets.db")
    for hours in (0, 1):                                                             # la segunda vez no se repite nada
        now = NOW + pd.Timedelta(hours=hours)
        got = upcoming.download(Web(games, {"w": fair | {"bwin.es": (1.3, 4.0)}, "m": fair}), ["bet365.es", "bwin.es"], now=now)
        d, _ = overpay.board(got, models[False], {}, now=now, women=models[True])
        assert overpay.record(ledger, d, got, models) == (1 if hours == 0 else 0)
    bet, seen = ledger.read("bet").iloc[0], ledger.read("forecasts")
    assert (bet["pick"], bet["where"], bet["odds"], bet["fixture"], bet["model"]["file"]) == ("Coco Gauff", "bwin.es", 4.0, "w", "Women")
    assert bet["net"] == pytest.approx(.3) and bet["p"] * bet["odds"] - 1 == pytest.approx(d.set_index("id").at["w", "value"], abs=.001)
    assert len(seen) == 1 and {g["fixture"]: g["net"] for g in seen["games"][0]} == {"w": .7, "m": .5}
    with closing(sqlite3.connect(ledger.path)) as con, pytest.raises(sqlite3.DatabaseError):
        con.execute("UPDATE log SET data = '{}'")
    assert ledger.verify() == []

    # no está en Kalshi: el resultado sale de nuestros datos y el cierre, de Pinnacle
    monkeypatch.setattr(paper_report.kalshi, "load_events", lambda *a, **k: pd.DataFrame(
        {"start": pd.to_datetime([]), "player_A": [], "player_B": [], "event_ticker": []}))
    monkeypatch.setattr(paper_report.kalshi, "update_events", lambda: (None, None, None))
    monkeypatch.setattr(paper_report, "closing", lambda tickers: {})
    monkeypatch.setattr(paper_report, "newest", lambda wta: tmp_path)
    monkeypatch.setattr(paper_report, "read_key", lambda: "")
    side = lambda q: {"players": {"0": [{"createdAt": f"2027-01-05T0{h}:00:00Z", "price": p, "active": True}
                                        for h, p in ((1, 9.), (5, q))]}}
    history = {"bookmakers": {"pinnacle": {"markets": {"121": {"outcomes": {"121": side(1.5), "122": side(3.0)}}}}}}
    monkeypatch.setattr(paper_report, "Client", lambda key: SimpleNamespace(get=lambda path, **q: history))
    old = {"tourney_date": "2026-12-28", "round": "F", "is_qualifying": 0, "is_retirement": 0, "score": "6-1 6-1",
           "winner_name": "Iga Swiatek",
           "loser_name": "Coco Gauff", "tourney_name": "United Cup"}
    later = at + timedelta(days=3)
    pd.DataFrame([old]).to_csv(tmp_path / "atp_matches_clean.csv", index=False)
    assert paper_report.settle(ledger, now=later) == 0                               # ese es otro partido entre las dos
    pd.DataFrame([old, old | {"tourney_date": "2027-01-04", "tourney_name": "Brisbane", "winner_name": "Coco Gauff",
                              "loser_name": "Iga Swiatek"}]).to_csv(tmp_path / "atp_matches_clean.csv", index=False)
    assert paper_report.settle(ledger, now=later) == 1 and paper_report.settle(ledger, now=later) == 0
    end = paper_report.results(ledger).iloc[0]
    assert end["paid"] == 4 and .3 < end["close"] < 1 / 3 and end["clv"] == pytest.approx(4 * end["close"] - 1)
