"""
Entrena la red neuronal (neural.py) y la compara con la regresión logística en los mismos partidos.

  0. Une los partidos masculinos y los femeninos (wta.py): aprende de todos y se afina solo con los masculinos.
     La femenina ve además las cuotas pasadas de las jugadoras (T-05).
  1. Entrena con 2005-2021, mide en validación (2022-2023) y ajusta ahí la calibración.
  2. Entrena con 2005-2023 y examina en test (2024 hasta la reserva final, que no se toca).
  3. Entrena con todos los datos y guarda el modelo para partidos futuros: uno afinado con los masculinos y otro con los femeninos.

Entrada : atp_matches_serve.csv, data/wta/atp_matches_serve.csv (wta.py), model_dataset.csv,
          models/model_train.joblib y model_trainval.joblib
Salida  : models/neural_train.pt, neural_trainval.pt, neural_final.pt, neural_wta.pt | state/sequences.pkl
          predictions_neural.csv (validación y test) | train_neural_report.txt

Ejecutar:  python -m predictor.model.train_neural           (≈ 40 min con GPU; bastante más sin ella)
           python -m predictor.model.train_neural --wta     (solo la red femenina, ≈ 9 min)
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

from predictor.common import MODELS_DIR, REPORTS, TABLES, CalibratedModel, calibration_table, logloss, save_state
from predictor.data.build_model_dataset import assign_split
from predictor.model.neural import DEVICE, NeuralModel, prepare_training

KEY = ["tourney_id", "round", "winner_id", "loser_id"]


def ci(diff):
    """Media e intervalo de confianza del 95 % de una diferencia por partido."""
    return f"{diff.mean():+.4f} ± {1.96 * diff.std(ddof=1) / np.sqrt(len(diff)):.4f}"


def logistic_predictions(d):
    """Regresión logística de referencia, sin fuga: la de 2005-2021 para validación y la de 2005-2023 para test."""
    trainval = joblib.load(MODELS_DIR / "model_trainval.joblib")["model"]
    train = CalibratedModel(joblib.load(MODELS_DIR / "model_train.joblib")["model"], trainval.a)
    p = np.full(len(d), np.nan)
    for split, model in (("val", train), ("test", trainval)):
        mk = (d["split"] == split).to_numpy()
        p[mk] = model.predict(d[mk])
    return p


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    m = pd.read_csv(TABLES / "atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"])
    data, k, history = prepare_training(m, women_prices=True)
    atp = ~k["is_wta"].to_numpy()
    split = assign_split(k["tourney_date"])
    years = (k["tourney_date"].dt.year + k["tourney_date"].dt.day_of_year / 365.0).to_numpy()
    # las retiradas no se usan para entrenar, sí para evaluar; la reserva final, para nada
    ok = ((k["is_retirement"] == 0) & (split != "reserva")).to_numpy()
    until = lambda mk: str(k.loc[mk, "tourney_date"].max().date())
    # la femenina se usa sin calibrar, como se probó en S-02
    NeuralModel.fit(data, np.where(ok)[0], years, np.where(ok & ~atp)[0], trained_until=until(ok)).save("neural_wta")
    if "--wta" in sys.argv:
        print("Guardado: models/neural_wta.pt")
        return
    data = prepare_training(m)[0]
    save_state("sequences", history)
    say(f"RED NEURONAL CON SECUENCIAS | entrenada en {DEVICE}")

    p_win = np.full(len(k), np.nan)
    tr, va, te = ok & (split == "train"), atp & (split == "val"), atp & (split == "test")
    net = NeuralModel.fit(data, np.where(tr)[0], years, np.where(tr & atp)[0], trained_until=until(tr))
    raw = net.winner_proba(data, np.where(va)[0], calibrated=False)
    # se añade el partido en espejo: la calibración necesita ver las dos clases
    a = CalibratedModel.fit_scale(np.r_[np.ones(len(raw)), np.zeros(len(raw))], np.r_[raw, 1 - raw])
    p_win[va] = CalibratedModel.apply(raw, a)
    net.save("neural_train")

    tv = ok & np.isin(split, ["train", "val"])
    net = NeuralModel.fit(data, np.where(tv)[0], years, np.where(tv & atp)[0], trained_until=until(tv))
    net.a = a
    p_win[te] = net.winner_proba(data, np.where(te)[0])
    net.save("neural_trainval")

    final = NeuralModel.fit(data, np.where(ok)[0], years, np.where(ok & atp)[0], trained_until=until(ok))
    final.a = a
    final.save("neural_final")
    say(f"Calibración ajustada en validación: a = {a:.3f}\n")

    # ---------- comparación con la logística en los mismos partidos ----------
    d = pd.read_csv(TABLES / "model_dataset.csv", parse_dates=["match_date"])
    d = d[d["split"].isin(["val", "test"])].reset_index(drop=True)
    d["p_logistic"] = logistic_predictions(d)
    a_won = d["target"] == 1
    d["winner_id"] = np.where(a_won, d["player_A_id"], d["player_B_id"])
    d["loser_id"] = np.where(a_won, d["player_B_id"], d["player_A_id"])
    p = k[KEY].assign(p_win=p_win)[~np.isnan(p_win)].drop_duplicates(KEY)
    d = d.merge(p, on=KEY, how="left", validate="m:1")
    assert d["p_win"].notna().all(), "Hay partidos sin predicción de la red"
    d["prob_A"] = np.where(d["target"] == 1, d["p_win"], 1 - d["p_win"])

    say(f"{'':34s} {'partidos':>9s} {'logística':>10s} {'red':>8s} {'acierto':>9s}   mejora de log-loss (IC 95 %)")
    for name, mk in [("Validación 2022-2023", d["split"] == "val"), ("Test 2024 en adelante", d["split"] == "test"),
                     ("  circuito principal", (d["split"] == "test") & (d["level_source"] == "main")),
                     ("  Challenger", (d["split"] == "test") & (d["level_source"] != "main"))]:
        g = d[mk]
        y = g["target"].to_numpy()
        l_log = -np.log(np.where(y == 1, g["p_logistic"], 1 - g["p_logistic"]))
        l_net = -np.log(g["p_win"].to_numpy())
        say(f"{name:34s} {len(g):9,d} {l_log.mean():10.4f} {l_net.mean():8.4f} {(g['p_win'] > 0.5).mean():9.2%}   {ci(l_log - l_net)}")

    test = d[d["split"] == "test"]
    say("\nCalibración en test: probabilidad que se daba al favorito y veces que ganó")
    say(f"  {'tramo':>10s} {'partidos':>9s} {'predicho':>9s} {'real':>7s}")
    for lo, hi, n, pred, real in calibration_table(test["target"], test["prob_A"]):
        say(f"  {f'{lo:.2f}-{hi:.2f}':>10s} {n:9d} {pred:9.1%} {real:7.1%}")
    assert abs(logloss(test["target"], test["prob_A"]) + np.log(test["p_win"]).mean()) < 1e-6

    d["confidence"] = np.maximum(d["prob_A"], 1 - d["prob_A"])
    d["hit"] = (d["p_win"] > 0.5).astype(int)
    d[["split", "match_date", "tourney_id", "tourney_name", "level_source", "surface", "round", "player_A_id",
       "player_A_name", "player_B_id", "player_B_name", "prob_A", "p_logistic", "target", "hit", "confidence",
       "is_retirement"]].to_csv(TABLES / "predictions_neural.csv", index=False)
    with open(REPORTS / "train_neural_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\nGuardado: models/neural_*.pt, predictions_neural.csv y train_neural_report.txt")


if __name__ == "__main__":
    main()
    # PyTorch 2.14 con Python 3.15 en Windows falla al cerrar el intérprete si se ha entrenado, con todo ya
    # guardado. Se sale sin ese cierre para no dar por fallido el pipeline; un error en main() no llega aquí.
    sys.stdout.flush()
    os._exit(0)
