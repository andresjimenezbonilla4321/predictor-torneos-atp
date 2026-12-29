"""Los partidos que se dibujan: uno por jugar, con los datos hasta hoy, y tres ya jugados que la red no vio al entrenar."""
import numpy as np
import pandas as pd

from predictor.common import TABLES, newest
from predictor.model.neural import NeuralModel, prepare
from predictor.model.scores import forecast
from predictor.visual.activations import future_match, past_match

# ------------------------- CONFIGURACIÓN -------------------------
MODEL = "neural_trainval"                                              # entrenado solo hasta 2023
TODAY = ("Carlos Alcaraz", "Jannik Sinner", "Hard", 3)                 # como si jugaran hoy, con la red y los datos de la web
PLAYED = (("Roland Garros", 2025, "F"), ("Wimbledon", 2025, "SF"), ("Australian Open", 2025, "F"))
ROUNDS = {"F": "Final", "SF": "Semifinal", "QF": "Cuartos de final"}
SURFACE = {"Hard": "pista dura", "Clay": "tierra batida", "Grass": "hierba", "Carpet": "moqueta"}
# -----------------------------------------------------------------


def played():
    """La red y los tres partidos: (partido, scores.Forecast desde el ganador, [ganador, perdedor], título, nota)."""
    data, k, _ = prepare(pd.read_csv(TABLES / "atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"]))
    model, out = NeuralModel.load(MODEL), []
    for tourney, year, rnd in PLAYED:
        found = (k["tourney_name"].str.lower() == tourney.lower()) & (k["tourney_date"].dt.year == year) & (k["round"] == rnd)
        row = int(np.flatnonzero(found)[0])
        winner, loser = k.iloc[row][["winner_name", "loser_name"]]
        p = float(model.winner_proba(data, np.array([row]))[0])
        print(f"{tourney} {year}: {winner} {p:.1%} - {loser} {1 - p:.1%} (ganó {winner})")
        f = forecast(p, model.past_scores(data, np.array([row]))[0], int(k.iloc[row]["best_of"]))
        out.append((past_match(data, row), f, [winner, loser], f"Ya jugado: {ROUNDS[rnd].lower()} de {tourney} {year}",
                    f"Ganó {winner}. La red solo conocía partidos anteriores."))
    return model, out


def future(pr, a, b, surface, is_main, f):
    """Lo mismo para un partido por jugar. pr: predict.Predictor; a, b: ids; f: lo que da pr.forecast desde el lado de a."""
    who = [pr.name(a), pr.name(b)]
    title = f"{who[0]} – {who[1]}, {SURFACE[surface]}, al mejor de {f.best_of}, {pr.date:%d-%m-%Y}"
    idle = "; ".join(f"{name}, {pr.day - pr.elo['last_day'][i]} días" for name, i in zip(who, (a, b)) if i in pr.elo["last_day"])
    return (future_match(pr, a, b, surface, f.best_of, int(is_main)), f, who, title,
            f"Datos hasta el {pr.data_end:%d-%m-%Y}. Sin jugar: {idle}.")


def today():
    """La red de la web y el partido TODAY con los datos hasta hoy, o (None, []) si aún no se han bajado."""
    folder = newest()
    if folder is None:
        return None, []
    from predictor.model.predict import Predictor
    pr, (*names, surface, best_of) = Predictor(folder=folder), TODAY
    a, b = map(pr.find_player, names)
    f = pr.forecast(a, b, surface, best_of, 1)
    print(f"Hoy, {pr.date:%d-%m-%Y}: {names[0]} {f.win:.1%} - {names[1]} {1 - f.win:.1%} (datos hasta el {pr.data_end:%d-%m-%Y})")
    return pr.neural, [future(pr, a, b, surface, True, f)]
