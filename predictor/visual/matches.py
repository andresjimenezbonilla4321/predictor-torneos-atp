"""Los partidos que se dibujan: tres ya jugados, que la red no vio al entrenar, o uno futuro entre dos jugadores."""
import numpy as np
import pandas as pd

from predictor.common import TABLES
from predictor.model.neural import NeuralModel, prepare
from predictor.model.scores import forecast
from predictor.visual.activations import future_match, past_match

# ------------------------- CONFIGURACIÓN -------------------------
MODEL = "neural_trainval"                                              # entrenado solo hasta 2023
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
        out.append((past_match(data, row), f, [winner, loser], f"{ROUNDS[rnd]} de {tourney} {year}",
                    f"Ganó {winner}. La red solo conocía partidos anteriores."))
    return model, out


def future(pr, a, b, surface, is_main, f):
    """Lo mismo para un partido por jugar. pr: predict.Predictor; a, b: ids; f: lo que da pr.forecast desde el lado de a."""
    who = [pr.name(a), pr.name(b)]
    title = f"{who[0]} – {who[1]}, {SURFACE[surface]}, al mejor de {f.best_of}"
    return (future_match(pr, a, b, surface, f.best_of, int(is_main)), f, who, title,
            f"Para la red, el favorito es {who[0] if f.win >= .5 else who[1]}.")
