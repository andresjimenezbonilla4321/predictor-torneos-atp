"""La prueba en papel con partidos nuevos (V-04): no toca la reserva, no cambia de red y decide solo cuando toca."""
import pandas as pd
import pytest

from predictor.betting import forward
from predictor.common import RESERVE_START
from predictor.markets import oddspapi


def test_only_closed_windows_after_the_start():
    assert list(forward.closed_windows(pd.Timestamp("2026-12-30"))) == []
    assert list(forward.closed_windows(pd.Timestamp("2027-01-10 12:00"))) == []           # acabó hace menos de un día
    w = list(forward.closed_windows(pd.Timestamp("2027-01-25")))
    assert w[0][0] == pd.Timestamp("2027-01-01") > pd.Timestamp(RESERVE_START) and w[0][1] == w[1][0] and len(w) == 2


def test_reserve_stays_closed_by_default():
    def game(i, day):
        return {"fixtureId": i, "categoryName": "ATP", "tournamentName": "X, Men Singles", "statusId": 2, "startTime": f"{day}T10:00:00Z",
                "participant1Name": "Uno, A", "participant2Name": "Dos, B"}
    raw = [game("antes", "2026-05-10"), game("prueba", "2027-01-05")]
    assert list(oddspapi.tidy_fixtures(raw)["id"]) == ["antes"]
    assert list(oddspapi.tidy_fixtures(raw, until="2027-01-20")["id"]) == ["antes", "prueba"]


def test_refuses_another_network(tmp_path, monkeypatch):
    (tmp_path / "papel_2027").mkdir()
    (tmp_path / "papel_2027" / "neural_final.pt").write_bytes(b"otra red")
    monkeypatch.setattr(forward, "MODELS_DIR", tmp_path)
    for wta in (False, True):                              # una distinta y una que falta
        with pytest.raises(SystemExit, match="no es la red"):
            forward.network(wta)


def _bets(n, profit):
    return pd.DataFrame({"tourney": [f"t{i % 40}" for i in range(n)], "profit": [profit + (.5 if i % 2 else -.5) for i in range(n)],
                         "edge": .05, "retired": False})


def test_decides_only_when_there_are_enough_bets(monkeypatch):
    few = forward.decision(_bets(199, .1))
    assert all("todavía no se decide" in x for x in few)
    price, profit = forward.decision(_bets(1159, .1))
    assert "CUMPLE" in price and "todavía no se decide" in profit
    good, bad = _bets(1160, .6), _bets(1160, -.2)
    assert forward.decision(good)[1].endswith("-> CUMPLE") and forward.decision(bad)[1].endswith("no cumple")
    late = pd.concat([bad, _bets(5000, 5)])                # las que llegan después de la decisión no la cambian
    assert forward.decision(late)[1] == forward.decision(bad)[1]
