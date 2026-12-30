"""
¿Dónde se equivoca la cuota de apertura? Árboles que corrigen la mezcla de cuota y red según el partido (tarea R-03 de docs/registro.md).

  python -m predictor.betting.correction        # ≈ 5 minutos, sin GPU; antes: python -m predictor.markets.opening

La mezcla de early.py usa los mismos dos pesos en todos los partidos. Aquí unos árboles (XGBoost) aprenden cuánto hay que moverla
según el circuito, la superficie, la experiencia, los parones o el desacuerdo entre casas. Da lo mismo mirar a un jugador que al
otro, y cada año se predice solo con los anteriores.

  Prueba 1  ¿Acierta más que la mezcla? Log-loss.
  Prueba 2  ¿Gana más que la regla de R-05 apostando en la apertura de bet365?

Los árboles se eligieron con 2018-2021 entre ocho opciones (redes, TabM, TabICL y formas de entrenar para ganar): ver el registro.
Es un ejercicio: no se sabe cuánto duraba cada precio ni cuánto dinero admitía.

Entrada : lo mismo que early.py y data/tables/model_dataset.csv | Salida: correction_report.txt
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from predictor.betting import early
from predictor.common import FEATURES, REPORTS, TABLES, close_reserve
from predictor.markets.opening import KEY
from predictor.model.evaluate import paired

FIRST = 2018                              # antes hay pocas temporadas con cuota de las que aprender
PERIODS = {"elegir": (2018, 2021), "decidir": (2022, 2023), "confirmar": (2024, 2026)}
MIN_VALUE = .10                           # el de R-05
SEEDS, HELD_OUT, AT_ONCE = 5, .15, 3      # copias; parte de los torneos que dice cuándo parar; años a la vez
PROFILE = [f for f in FEATURES if f not in ("age_diff", "ht_diff", "lefty_diff")]     # sin fichas rellenadas años después
SIDED = [*PROFILE, "price", "net", "gap", "mix", *(f"{h}_off" for h in early.HOUSES)]        # cambian de signo con el jugador
SHARED = [*(f"{h}_{x}" for h in early.HOUSES for x in ("margin", "missing")), "main", "five_sets", "sure", "stage",
          "hard", "clay", "grass"]
TREES = {"objective": "binary:logistic", "max_depth": 3, "eta": .03, "subsample": .7, "colsample_bytree": .7,
         "min_child_weight": 50, "reg_lambda": 5, "nthread": 5}
STAGE = {"R128": 0, "R64": 1, "R32": 2, "R16": 3, "RR": 3, "QF": 4, "SF": 5, "F": 6}


# ------------------------------- datos -------------------------------
def add_columns(d):
    """Lo que ven los árboles, desde el lado del ganador. `mix` es la mezcla de R-02, en logit: el punto de partida."""
    price, net = early.logit(d["avg_open"]), early.logit(d["neural"])
    new = {"price": price, "net": net, "gap": net - price, "mix": early.logit(early.forward([d["avg_open"], d["neural"]], d["year"])),
           "main": d["level_source"] == "main", "five_sets": d["best_of"] == 5, "sure": np.abs(price),
           "stage": d["round"].map(STAGE).fillna(2)}
    for h in early.HOUSES:
        new[f"{h}_off"] = early.logit(d[f"{h}_open"]) - price
        new[f"{h}_margin"] = 1 / d[f"{h}_win_open_w"] + 1 / d[f"{h}_win_open_l"] - 1
        new[f"{h}_missing"] = d[f"{h}_open"].isna()
    new |= {s.lower(): d["surface"] == s for s in ("Hard", "Clay", "Grass")}
    return d.assign(**{c: np.asarray(v, dtype=float) for c, v in new.items()})


def table():
    m = close_reserve(pd.read_csv(TABLES / "model_dataset.csv", low_memory=False), "match_date")
    won = m["target"].to_numpy() == 1
    m = m.assign(winner_id=np.where(won, m["player_A_id"], m["player_B_id"]), loser_id=np.where(won, m["player_B_id"], m["player_A_id"]))
    m[PROFILE] = m[PROFILE].mul(np.where(won, 1, -1), axis=0)
    m = m[[*KEY, *PROFILE, "surface", "best_of"]].drop_duplicates(KEY)
    d = add_columns(early.table().merge(m, on=KEY, how="inner", validate="one_to_one"))
    return d[np.isfinite(d["mix"])].sort_values("year", kind="stable").reset_index(drop=True)


# ------------------------------- árboles -------------------------------
def both_sides(d):
    """Cada partido dos veces, una por jugador: (entradas, quién gana, punto de partida)."""
    x = np.vstack([np.hstack([s * d[SIDED].to_numpy(float), d[SHARED].to_numpy(float)]) for s in (1, -1)])
    return x, np.r_[np.ones(len(d)), np.zeros(len(d))], np.r_[d["mix"], -d["mix"]]


def correct(past, now, seeds=SEEDS):
    """Logit de que gane el ganador real en los partidos de `now`, con lo aprendido en `past`."""
    import xgboost as xgb

    def matrix(d):
        x, y, start = both_sides(d)
        return xgb.DMatrix(x, label=y, base_margin=start)

    names, new, out = past["tourney_id"].unique(), matrix(now), np.zeros(len(now))
    for seed in range(seeds):
        held = past["tourney_id"].isin(np.random.default_rng(seed).choice(names, int(HELD_OUT * len(names)), replace=False))
        stop = matrix(past[held])
        model = xgb.train(TREES | {"seed": seed}, matrix(past[~held]), 1500, evals=[(stop, "stop")], early_stopping_rounds=100,
                          verbose_eval=False)
        z = model.predict(new, output_margin=True, iteration_range=(0, model.best_iteration + 1))
        out += (z[:len(now)] - z[len(now):]) / 2 / seeds
    return out


def yearly(d, first=FIRST):
    """`correct` en cada año desde `first`, aprendiendo solo de los anteriores. NaN antes."""
    out, years = np.full(len(d), np.nan), [y for y in sorted(d["year"].unique()) if y >= first]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for y, z in zip(years, pool.map(lambda y: correct(d[d["year"] < y], d[d["year"] == y]), years)):
            out[d["year"] == y] = z
    return out


# ------------------------------- informe -------------------------------
def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    d = table()
    z = yearly(d)
    fair = early.forward([early.others(d, "b365", "open"), d["neural"]], d["year"])
    rules = {"R-05: las demás casas + red": fair, "mezcla de R-02": early.sigmoid(d["mix"]), "árboles": early.sigmoid(z)}
    say("LOS ÁRBOLES QUE CORRIGEN LA CUOTA DE APERTURA | IC 95 % por torneos | reserva final cerrada")
    for name, (a, b) in PERIODS.items():
        k = d["year"].between(a, b).to_numpy()
        gain, half = paired(np.logaddexp(0, -d["mix"][k]) - np.logaddexp(0, -z[k]), d.loc[k, "tourney_id"])
        wide = 1 if name == "elegir" else early.Z_TWO
        say(f"\n{name.upper()}, {a}-{b}: {k.sum():,} partidos")
        say(f"   Prueba 1, log-loss frente a la mezcla: {gain:+.5f} ± {half:.5f}   {'CUMPLE' if gain - half > 0 else 'no cumple'}")
        say(f"   Prueba 2, 1 unidad en la apertura de bet365 si el valor pasa del {MIN_VALUE:.0%}")
        say(f"      {'':28s} {early.HEAD}   beneficio")
        for rule, p in rules.items():
            x = early.bets(d[k], p[k], "b365", "open", MIN_VALUE)
            ok = "CUMPLE" if early.passes(x, wide) else "no cumple"
            say(f"      {rule:28s} {early.describe(x, wide)}   {x['profit'].sum():+7.1f} u   {ok}")
    say(f"\n{early.NO_RETIRED}")
    say("No prueba que se pudiera cobrar: falta saber cuánto dura ese precio y cuánto dinero admite (R-09).")
    with open(REPORTS / "correction_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
