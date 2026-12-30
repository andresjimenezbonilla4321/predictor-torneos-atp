"""El historial de pronósticos (P-03): solo cuenta lo guardado antes, salen todos y otra persona lo puede comprobar."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from predictor.betting import history, overpay, paper
from predictor.betting.paper import Ledger, digest
from predictor.markets import kalshi
from predictor.markets.oddspapi import link

NOW = pd.Timestamp("2027-02-01 08:00", tz="UTC")


def _game(i, start="2027-02-01T12:00+00:00", net=.7, **changes):
    return {"fixture": i, "A": f"Ana {i.title()}uno", "B": f"Bea {i.title()}dos", "start": start, "net": net, "wta": False,
            "tournament": "Dallas, USA", "surface": "Hard", "best_of": 3} | changes


def _save(ledger, *games, now=NOW, **data):
    return ledger.append("forecasts", {"seen": "x", "games": list(games), "models": {}} | data, now.to_pydatetime())


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Un registro vacío y una carpeta de datos con los partidos que se le digan."""
    monkeypatch.setattr(history, "newest", lambda wta=False: tmp_path)
    monkeypatch.setattr(kalshi, "DIR", tmp_path / "sin kalshi")
    monkeypatch.setattr(history.upcoming, "DIR", tmp_path / "sin cuotas")

    def played(*rows):
        pd.DataFrame([{"tourney_date": "2027-02-01", "tourney_name": "Dallas", "round": "R32", "is_qualifying": 0, "is_retirement": 0,
                       "score": "6-1 6-1"} | r for r in rows]).to_csv(tmp_path / "atp_matches_clean.csv", index=False)

    return Ledger(tmp_path / "bets.db"), played


def _won(g, side, **changes):
    a, b = (g["A"], g["B"]) if side == "A" else (g["B"], g["A"])
    return {"winner_name": a, "loser_name": b} | changes


def test_hits_misses_and_the_rest_are_all_shown(world):
    ledger, played = world
    games = [_game("hit"), _game("miss"), _game("under", net=.4), _game("ret"), _game("void"), _game("lost")]
    _save(ledger, *games)
    played(_won(games[0], "A"), _won(games[1], "B"), _won(games[2], "B"), _won(games[3], "A", is_retirement=1),
           _won(games[4], "A", score="W/O"))
    assert history.settle(ledger, NOW.to_pydatetime()) == 0                                   # aún no se han jugado
    later = (NOW + pd.Timedelta(days=2)).to_pydatetime()
    assert history.settle(ledger, later) == 5 and history.settle(ledger, later) == 0          # una sola vez
    d = history.table(ledger, later).set_index("fixture")
    assert d["hit"].fillna(-1).to_dict() == {"hit": 1, "miss": 0, "under": 1, "ret": 1, "void": -1, "lost": -1}
    assert d.at["void", "how"] == history.UNPLAYED and d.at["lost", "how"] == history.WAITING and d.at["ret", "how"] == history.RETIRED
    s = history.summary(history.table(ledger, (NOW + pd.Timedelta(days=30)).to_pydatetime()))
    assert (s["saved"], s["played"], s["hits"], s["unplayed"], s["missing"]) == (6, 4, 3, 1, 1)
    assert s["expected"] == pytest.approx((.7 + .7 + .6 + .7) / 4)


def test_only_the_first_forecast_made_in_time_counts(world):
    ledger, _ = world
    first = _game("x", net=.7)
    _save(ledger, first, _game("tarde", start="2027-02-01T07:00+00:00"), _game("reserva", start="2026-12-31T12:00+00:00"))
    _save(ledger, _game("x", net=.2), first | {"fixture": "otro código", "net": .1}, now=NOW + pd.Timedelta(hours=1))
    d = history.forecasts(ledger)
    assert d["fixture"].tolist() == ["x"] and d["net"].tolist() == [.7]


def test_results_cannot_be_made_up(world):
    ledger, _ = world
    _save(ledger, _game("x"))
    end = {"games": [{"fixture": "x", "winner": "A", "how": "jugado"}]}
    with pytest.raises(ValueError, match="no ha empezado"):
        ledger.append("results", end, NOW.to_pydatetime())
    later = (NOW + pd.Timedelta(days=1)).to_pydatetime()
    with pytest.raises(ValueError, match="No hay ningún pronóstico"):
        ledger.append("results", {"games": [{"fixture": "y", "winner": "A", "how": "jugado"}]}, later)
    ledger.append("results", end, later)
    with pytest.raises(ValueError, match="ya tiene resultado"):
        ledger.append("results", end, later)


def test_the_public_copy_has_no_prices_and_anyone_can_check_it(world, monkeypatch):
    ledger, _ = world
    monkeypatch.setattr(overpay, "model_version", lambda pr: {})
    monkeypatch.setattr(paper, "utc_now", NOW.to_pydatetime)
    _save(ledger, _game("viejo", prices={"pinnacle": [1.5, 2.6]}))
    d = pd.DataFrame([{"id": "nuevo", "player_A": "Ana Uno", "player_B": "Bea Dos", "start": pd.Timestamp("2099-01-01"), "net": .6,
                       "wta": False, "tournament": "Dallas", "surface": "Hard", "best_of": 3}])
    for n, prices in ((1, None), (0, {"nuevo": {"pinnacle": [1.7, 2.2, "a", "b"]}}), (0, {"nuevo": {"pinnacle": [9, 1.1, "a", "b"]}})):
        assert overpay.save(ledger, d, "x", {False: None}, prices) == n             # la cuota puede llegar después, y vale la primera
    assert len(ledger.read("prices")) == 1
    rows = history.public(ledger)
    assert "pinnacle" not in json.dumps(rows) and [r["checkable"] for r in rows] == [False, True]
    r = rows[1]
    assert digest(r["previous"], r["row"], r["time"], r["kind"], r["data"]) == r["sha256"]
    assert ledger.seal.read_text(encoding="utf-8").splitlines()[r["row"]] == f"{r['row']},{r['sha256']}"
    assert history.table(ledger)["market"].between(.55, .65).any()              # las cuotas siguen en el registro, en otra fila


def test_collect_saves_games_without_prices(world, monkeypatch):
    ledger, _ = world
    monkeypatch.setattr(overpay, "model_version", lambda pr: {})
    game = {"id": "g", "tour": "ATP", "tournament": "Dallas", "player_A": "Ana Uno", "player_B": "Bea Dos",
            "start": "2099-01-01T10:00:00"}
    monkeypatch.setattr(history.upcoming, "next_games", lambda client, tours, now: [game])
    pr = SimpleNamespace(day=0, elo={"last_day": {1: 0, 2: 0}, "gen_r": {1: 0, 2: 0}, "gen_n": {}}, name={1: "Ana Uno", 2: "Bea Dos"}.get,
                         pairs_proba=lambda pairs, *a, **k: np.full(len(pairs), .6))
    for n in (1, 0):
        assert history.collect(ledger, None, {False: pr}, lambda games: {}) == n
    assert history.forecasts(ledger)["net"].tolist() == [.6] and ledger.read("prices").empty


def test_two_meetings_in_a_row_are_not_mixed_up():
    """La previa de esta semana no es el partido de la semana pasada, aunque no esté en la lista su cuadro."""
    base = {"winner_name": "Ana Uno", "loser_name": "Bea Dos", "round": "R16", "is_qualifying": 0}
    m = pd.DataFrame([base | {"tourney_name": "Sarasota CH", "tourney_date": "2026-04-06"},
                      base | {"tourney_name": "Tallahassee CH", "tourney_date": "2026-04-13", "winner_name": "Otra Tres",
                              "loser_name": "Mas Diez"}])
    f = {"player_A": "Ana Uno", "player_B": "Bea Dos", "round": "", "qualifying": False}
    f = pd.DataFrame([f | {"id": 1, "start": pd.Timestamp("2026-04-09"), "tournament": "ATP Challenger Sarasota, USA Men Singles"},
                      f | {"id": 2, "start": pd.Timestamp("2026-04-13"), "tournament": "ATP Challenger Tallahassee, USA Men Singles"}])
    assert link(f, m)["id"].tolist() == [1]
    other = f.iloc[:1].assign(tournament="ATP Challenger Otra Sede, USA Men Singles")
    assert link(other, m)["id"].tolist() == [1]                                 # la sede se llama de otra forma en nuestros datos: vale
