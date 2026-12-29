"""S-19: los partidos femeninos posteriores a junio de 2026, sacados de dos fuentes."""
import pandas as pd

from predictor.data import wta_live
from predictor.data.wta import SERVE, convert


def _minor(rows):
    return pd.DataFrame(rows, columns=["event_date", "tourney_name", "category", "winner_id", "loser_id", "score"]).assign(
        surface="Hard", winner_name="A B", loser_name="C D", source="valuebetennis")


def _id(n, source="sackmann"):
    return f"{source}:wta:{n}"


def test_rounds_are_deduced_from_the_order():
    v = wta_live.minor(_minor([
        ("2026-11-22", "W75 Trnava", "Challenger", _id(1), _id(3), "6-1 6-1"),                 # la final, aunque venga la primera
        ("2026-11-20", "W75 Trnava", "Challenger", _id(1), _id(2), "6-3 4-6 10-8"),
        ("2026-11-20", "W75 Trnava", "Challenger", _id(3), _id(4, "valuebetennis"), "7-6(4) 6-2"),
        ("2026-11-24", "W75 Trnava", "Challenger", _id(1), _id(3), "6-0 6-0"),                 # otra semana, otro torneo
        ("2026-11-20", "U.S. Open - New York", "Grand Chelem", _id(5), _id(6), "6-1 6-1")]))
    v = v.sort_values(["tourney_name", "day"], kind="stable")
    assert v["round"].tolist() == ["Q3", "SF", "SF", "F", "F"] and v["tourney_id"].nunique() == 3
    assert v["score"].tolist()[1:3] == ["6-3 4-6 [10-8]", "7-6 6-2"] and v["start"].dt.dayofweek.eq(0).all()
    assert wta_live.NEW_ID + 4 in v["loser_id"].tolist()
    levels = convert(v.assign(tourney_date=20261116, **dict.fromkeys(SERVE, 0)))
    assert levels["level_source"].eq("challenger_qual").all()


def test_a_match_in_both_sources_counts_once():
    day = pd.Timestamp
    known = pd.DataFrame({"winner_id": [1, 1], "loser_id": [2, 2], "start": [day("2026-06-01"), day("2026-02-01")]})
    new = pd.DataFrame({"winner_id": [1, 2, 1], "loser_id": [2, 1, 2], "day": [day("2026-06-05"), day("2026-06-05"), day("2026-09-05")]})
    assert wta_live.unseen(new, known).index.tolist() == [1, 2]


def test_new_players_get_a_name():
    players = pd.DataFrame({"player_id": [1], "name_first": ["Iga"], "name_last": ["Swiatek"], "dob": [20010531]})
    m = pd.DataFrame({"winner_id": [1, 9], "loser_id": [9, 1], "winner_name": ["Iga Swiatek", "Ana De La Paz"],
                      "loser_name": ["Ana De La Paz", "Iga Swiatek"]})
    p = wta_live.add_players(players, m).set_index("player_id")
    assert len(p) == 2 and p.loc[9, "name_first"] == "Ana" and p.loc[9, "name_last"] == "De La Paz"
