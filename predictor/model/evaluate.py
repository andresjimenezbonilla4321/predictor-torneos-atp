"""
Evaluación única del proyecto: todas las decisiones se toman con las cifras de este script.

  python -m predictor.model.evaluate                        # control: cifras publicadas en el README (unos segundos)
  python -m predictor.model.evaluate --yearly               # además, reentrena y evalúa año a año, 2015-2023 (≈ 30 min con GPU)
  python -m predictor.model.evaluate --candidate otro.csv   # compara otras predicciones (formato de predictions_neural.csv)

Reglas que aplica siempre:
  - Los modelos se comparan en los mismos partidos, por pares y con IC 95 %.
  - Las retiradas cuentan al evaluar. La red también aprende de ellas (S-21); la regresión logística, no.
  - La reserva final (desde RESERVE_START) queda fuera salvo con --open-reserve. Solo sirve una vez por puerta.

Entrada : predictions_neural.csv, model_dataset.csv, cuotas (compare_odds.py), atp_matches_serve.csv y data/wta/ (--yearly)
Salida  : evaluate_report.txt | predictions_yearly.csv (--yearly)
"""
import argparse
import atexit
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from predictor.common import (FEATURES, REPORTS, RESERVE_START, TABLES, CalibratedModel, SymmetricModel, accuracy,
                              calibration_table, close_reserve)

# ------------------------- CONFIGURACIÓN -------------------------
YEARS = (2015, 2023)      # evaluación año a año; 2024 en adelante es control
WORKERS = 1               # años que se entrenan a la vez en la GPU (≈ 4 GB cada uno)
KEY = ["tourney_id", "round", "player_A_id", "player_B_id"]
YEARLY_CSV = "predictions_yearly.csv"
MODELS = {"elo": "Elo", "logistic": "Logística", "neural": "Red"}
# -----------------------------------------------------------------


# ------------------------------- piezas comunes -------------------------------
def loss(p_winner):
    """Log-loss de cada partido a partir de la probabilidad que se daba al ganador."""
    return -np.log(np.clip(np.asarray(p_winner, dtype=float), 1e-6, 1))


def winner_prob(df, col):
    """Probabilidad que se daba al ganador real, desde la de A."""
    return np.where(df["target"] == 1, df[col], 1 - df[col])


def paired(diff, groups=None):
    """
    Media de una diferencia por partido y semiancho de su IC 95 %. Con groups (el torneo) no supone que los
    partidos de un mismo torneo sean independientes.
    """
    d = np.asarray(diff, dtype=float)
    r = d - d.mean()
    if groups is None:
        return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    sums = np.bincount(pd.factorize(np.asarray(groups))[0], weights=r)
    c = len(sums)
    return d.mean(), 1.96 * np.sqrt((sums ** 2).sum() * c / max(c - 1, 1)) / len(d)


def gain(base, new, groups=None):
    """Texto con la mejora de log-loss de new sobre base (positiva = new es mejor)."""
    m, h = paired(loss(base) - loss(new), groups)
    return f"{m:+.4f} ± {h:.4f}"


# ------------------------------- control: cifras del README -------------------------------
def control_predictions(path=TABLES / "predictions_neural.csv", open_reserve=False):
    """Validación y test con una columna por modelo."""
    d = close_reserve(pd.read_csv(path, parse_dates=["match_date"]), "match_date", open_reserve)
    elo = pd.read_csv(TABLES / "model_dataset.csv", usecols=KEY + ["elo_prob_A"]).drop_duplicates(KEY)
    d = d.merge(elo, on=KEY, how="left", validate="m:1").rename(
        columns={"elo_prob_A": "elo", "p_logistic": "logistic", "prob_A": "neural"})
    if d["elo"].isna().any():
        raise SystemExit(f"{path} no corresponde a model_dataset.csv: ejecuta python -m predictor.model.train_neural")
    return d


def control_report(say, open_reserve=False):
    d = control_predictions(open_reserve=open_reserve)
    is_main = d["level_source"] == "main"
    test = d["split"] == "test"
    say("1) CONTROL: modelos entrenados sin ver estos partidos")
    say(f"   {'':26s} {'partidos':>9s}" + "".join(f" {n:>17s}" for n in MODELS.values()) + "   mejora red - logística (IC 95 %)")
    for name, mk in [("Validación 2022-2023", ~test), ("Test 2024 en adelante", test),
                     ("  circuito principal", test & is_main), ("  Challenger", test & ~is_main)]:
        g = d[mk]
        p = {c: winner_prob(g, c) for c in MODELS}
        say(f"   {name:26s} {len(g):9,d}" + "".join(f"   {loss(p[c]).mean():.4f} {(p[c] > .5).mean():7.2%}" for c in MODELS)
            + f"   {gain(p['logistic'], p['neural'])}  (por torneos: {gain(p['logistic'], p['neural'], g['tourney_id'])})")
    say("   Cada modelo: log-loss y acierto.")

    say("\n   Calibración de la red en test: probabilidad del favorito y veces que ganó")
    say("   " + " | ".join(f"{lo:.2f}-{hi:.2f}: {pred:.1%} → {real:.1%}"
                           for lo, hi, _, pred, real in calibration_table(d.loc[test, "target"], d.loc[test, "neural"])))
    return d


def odds_report(say, open_reserve=False):
    from predictor.markets.compare_odds import load_odds, match_with_odds, model_predictions
    players = pd.read_csv(TABLES / "atp_players.csv", low_memory=False)
    odds = load_odds(open_reserve)
    say("\n2) FRENTE A LA CASA (circuito principal con cuota, margen quitado con Shin)")
    say(f"   {'':26s} {'partidos':>9s} {'casa':>17s} {'Red':>17s} {'Logística':>17s}   distancia red - casa (IC 95 %)")
    for split, name in (("val", "Validación 2022-2023"), ("test", "Test 2024 en adelante")):
        g, _ = match_with_odds(close_reserve(model_predictions(split), "match_date", open_reserve), odds, players)
        p = {c: winner_prob(g, c) for c in ("p_book", "p_model", "p_logistic")}
        acc = lambda v: accuracy(np.ones(len(v)), v)
        far = -paired(loss(p["p_book"]) - loss(p["p_model"]))[0], paired(loss(p["p_book"]) - loss(p["p_model"]))[1]
        say(f"   {name:26s} {len(g):9,d}" + "".join(f"   {loss(v).mean():.4f} {acc(v):7.2%}" for v in p.values())
            + f"   {far[0]:+.4f} ± {far[1]:.4f}")


def candidate_report(say, path):
    """Compara otras predicciones con la red vigente en los partidos comunes."""
    d = control_predictions()
    c = pd.read_csv(path, usecols=KEY + ["prob_A"]).drop_duplicates(KEY).rename(columns={"prob_A": "candidate"})
    n = len(d)
    d = d.merge(c, on=KEY, how="inner", validate="m:1")
    say(f"\nCANDIDATO {path} frente a la red vigente ({len(d):,} de {n:,} partidos en común)")
    for name, mk in [("Validación 2022-2023 (decide)", d["split"] == "val"), ("Test 2024 en adelante", d["split"] == "test")]:
        g = d[mk]
        if len(g):
            old, new = winner_prob(g, "neural"), winner_prob(g, "candidate")
            say(f"   {name:32s} {len(g):7,d}   {loss(old).mean():.4f} → {loss(new).mean():.4f}   mejora {gain(old, new)}"
                f"  (por torneos: {gain(old, new, g['tourney_id'])})")


# ------------------------------- año a año -------------------------------
def yearly_rows(k, year):
    """Partidos para entrenar (los años anteriores) y para evaluar (el año, sin la reserva final)."""
    y = k["tourney_date"].dt.year
    train = y < year
    test = (y == year) & (k["tourney_date"] < pd.Timestamp(RESERVE_START))
    return np.where(train)[0], np.where(test)[0]


def logistic_winner_proba(diffs, dates, train, test):
    """Regresión logística de train_best.py con filas (ganador, perdedor)."""
    from predictor.model.train_best import LOGREG_TAU
    sign = np.where(np.random.default_rng(42).random(len(train)) < 0.5, -1.0, 1.0)     # hacen falta las dos clases
    df = pd.DataFrame(diffs[train, :len(FEATURES)] * sign[:, None], columns=FEATURES)
    df["match_date"], df["target"] = dates.iloc[train].to_numpy(), (sign > 0).astype(int)
    model = SymmetricModel("LogReg", "logreg", tau=LOGREG_TAU).fit(df)
    return model.predict(pd.DataFrame(diffs[test, :len(FEATURES)], columns=FEATURES))


_CACHE = {}


def _init_worker():
    from predictor.model.neural import prepare_training
    m = pd.read_csv(TABLES / "atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"])
    _CACHE["data"], _CACHE["k"], _ = prepare_training(m)
    atexit.register(os._exit, 0)      # PyTorch con Python 3.15 en Windows falla al cerrar tras entrenar


def _run_year(year):
    from predictor.model.neural import NeuralModel
    data, k = _CACHE["data"], _CACHE["k"]
    train, test = yearly_rows(k, year)
    atp = ~k["is_wta"].to_numpy()
    tune, test = train[atp[train]], test[atp[test]]      # los femeninos solo sirven para entrenar la red
    dates = k["tourney_date"]
    when = (dates.dt.year + dates.dt.day_of_year / 365.0).to_numpy()
    out = k.iloc[test][["tourney_date", "tourney_id", "level_source", "surface", "round", "winner_id", "loser_id",
                        "is_retirement"]].copy()
    out.insert(0, "year", year)
    out["elo"] = 1 / (1 + 10 ** (-(k["elo_w"] - k["elo_l"]).to_numpy()[test] / 400))
    ended = tune[(k["is_retirement"] == 0).to_numpy()[tune]]      # la logística no aprende de las retiradas
    out["logistic"] = logistic_winner_proba(data["diffs"], dates, ended, test)
    out["neural"] = NeuralModel.fit(data, train, when, tune).winner_proba(data, test, calibrated=False)
    return out


def calibrate_forward(d, cols=("logistic", "neural")):
    """Calibra cada año solo con las predicciones de los años anteriores (el primero queda sin calibrar)."""
    d = d.copy()
    raw = d[list(cols)].copy()
    for year in sorted(d["year"].unique()):
        now, past = d["year"] == year, d["year"] < year
        for c in cols:
            if past.any():
                p = raw.loc[past, c].to_numpy()
                a = CalibratedModel.fit_scale(np.r_[np.ones(len(p)), np.zeros(len(p))], np.r_[p, 1 - p])
                d.loc[now, c] = CalibratedModel.apply(raw.loc[now, c], a)
    return d


def yearly_report(say, first, last, workers):
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        d = pd.concat(pool.map(_run_year, range(first, last + 1)), ignore_index=True)
    d.to_csv(TABLES / YEARLY_CSV, index=False)
    d = calibrate_forward(d)
    say("\n3) AÑO A AÑO: cada año se predice con modelos entrenados solo con los anteriores")
    say(f"   {'':14s} {'partidos':>9s} {'Elo':>8s} {'Logística':>10s} {'Red':>8s} {'acierto red':>12s}   mejora red - logística (IC 95 %)")
    wins = 0
    for name, g in [*((str(y), g) for y, g in d.groupby("year")), ("TOTAL", d),
                    ("  principal", d[d["level_source"] == "main"]), ("  Challenger", d[d["level_source"] != "main"])]:
        wins += name.isdigit() and paired(loss(g["logistic"]) - loss(g["neural"]))[0] > 0
        say(f"   {name:14s} {len(g):9,d} {loss(g['elo']).mean():8.4f} {loss(g['logistic']).mean():10.4f} "
            f"{loss(g['neural']).mean():8.4f} {(g['neural'] > .5).mean():12.2%}   {gain(g['logistic'], g['neural'])}"
            + (f"  (por torneos: {gain(g['logistic'], g['neural'], g['tourney_id'])})" if not name.isdigit() else ""))
    say(f"   La red mejora a la logística en {wins} de {d['year'].nunique()} años.")
    say("   La configuración de la red se eligió con 2019-2021: esos años no son del todo independientes.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yearly", action="store_true", help="reentrenar y evaluar año a año")
    ap.add_argument("--years", type=int, nargs=2, default=YEARS, metavar=("DESDE", "HASTA"))
    ap.add_argument("--workers", type=int, default=WORKERS, help="años que se entrenan a la vez")
    ap.add_argument("--candidate", help="CSV con otras predicciones para comparar con las vigentes")
    ap.add_argument("--open-reserve", action="store_true",
                    help=f"incluir la reserva final (desde {RESERVE_START}): solo sirve una vez por puerta")
    args = ap.parse_args()
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    if args.candidate:
        candidate_report(say, args.candidate)
        return
    say(f"EVALUACIÓN | reserva final desde {RESERVE_START}: {'ABIERTA' if args.open_reserve else 'cerrada'}\n")
    control_report(say, args.open_reserve)
    odds_report(say, args.open_reserve)
    if args.yearly:
        yearly_report(say, *args.years, args.workers)
        with open(REPORTS / "evaluate_report.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
        print(f"\nGuardado: evaluate_report.txt y {YEARLY_CSV}")


if __name__ == "__main__":
    main()
