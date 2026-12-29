"""Dibuja la red en tres partidos que no vio al entrenar: docs/red_neuronal.html (en vivo) y docs/red_neuronal.webp"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neural import NeuralModel, prepare
from predictor.visual.activations import past_match
from predictor.visual.capture import save_image
from predictor.visual.explain import named
from predictor.visual.page import page, picture

# ------------------------- CONFIGURACIÓN -------------------------
PAGE, IMAGE = Path("docs/red_neuronal.html"), Path("docs/red_neuronal.webp")
MODEL = "neural_trainval"                                              # entrenado solo hasta 2023
MATCHES = (("Roland Garros", 2025, "F"), ("Wimbledon", 2025, "SF"), ("Australian Open", 2025, "F"))
ROUNDS = {"F": "Final", "SF": "Semifinal", "QF": "Cuartos de final"}
# -----------------------------------------------------------------


def draw_match(model, data, k, tourney, year, rnd):
    """Lo que la página necesita de un partido ya jugado. data, k: neural.prepare."""
    found = (k["tourney_name"].str.lower() == tourney.lower()) & (k["tourney_date"].dt.year == year) & (k["round"] == rnd)
    row = int(np.flatnonzero(found)[0])
    winner, loser = k.iloc[row][["winner_name", "loser_name"]]
    p = float(model.winner_proba(data, np.array([row]))[0])
    print(f"{tourney} {year}: {winner} {p:.1%} - {loser} {1 - p:.1%} (ganó {winner})")
    return picture(model, past_match(data, row), p, [winner, loser], f"{ROUNDS[rnd]} de {tourney} {year}",
                   f"Ganó {winner}. La red solo conocía partidos anteriores.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-image", action="store_true", help="solo la página")
    args = ap.parse_args()

    data, k, _ = prepare(pd.read_csv("atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"]))
    model = NeuralModel.load(MODEL)
    if not named(model.nets[0]):
        print("La red ha cambiado: se dibuja sin nombres, porque sus neuronas ya no son las que se estudiaron.")
    html = page([draw_match(model, data, k, *match) for match in MATCHES])
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(html, encoding="utf-8")
    print(f"Guardado: {PAGE} ({PAGE.stat().st_size / 1e6:.1f} MB) | red entrenada hasta {model.trained_until}")
    if not args.no_image:
        n = save_image(PAGE, IMAGE)
        print(f"Guardado: {IMAGE} ({n} fotogramas, {IMAGE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
