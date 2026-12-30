"""
La estrategia de apertura, sin cambiar nada, en el tenis femenino (tarea S-02 de docs/registro.md).

  python -m predictor.betting.women          # la primera vez, ≈ 10 minutos con GPU; después, segundos

El archivo de cuotas trae también los partidos femeninos, y sus aperturas no se habían mirado nunca. Por eso es una prueba más
limpia que repetir los masculinos. Se copia la regla de R-08 tal cual:
  Señal    Las demás casas al abrir y la red, con los pesos que ya se usaban cada año en el circuito masculino.
  Apuesta  En la apertura de bet365, si el valor pasa del 10 %. Un cuarto de Kelly con los topes de B-03.
Solo cambia la red: la misma, entrenada con los dos circuitos y afinada al final con el femenino (como en K-06). Con partidos
hasta 2021 predice 2022-2023, y hasta 2023 predice 2024 - 7 jun. 2026.

Entrada : odds/opening/tennis.zip (opening.py), data/wta/ (wta.py) y lo mismo que early.py
Salida  : odds/opening/matched_wta.csv.gz | data/wta/predictions_wta.csv | women_report.txt
"""
import os
import sys
import zipfile

import numpy as np
import pandas as pd

from predictor.betting import early
from predictor.betting.audit import MIN_VALUE, suspicious
from predictor.betting.strategy import HEAD, HOUSE, PERIODS, bets, describe, during, passes
from predictor.common import REPORTS, TABLES, WTA_SERVE, close_reserve, to_predict
from predictor.markets import opening
from predictor.markets.opening import KEY
from predictor.model.evaluate import loss, paired

MATCHED = opening.DIR / "matched_wta.csv.gz"
PREDICTIONS = WTA_SERVE.parent / "predictions_wta.csv"
LAST_SEEN = {"decidir": 2021, "confirmar": 2023}          # último año con el que aprende la red de cada periodo


def link_odds():
    """Une las cuotas femeninas con nuestros partidos, igual que opening.py con los masculinos."""
    opening.download()
    with zipfile.ZipFile(opening.ZIP) as z, z.open(opening.INSIDE) as f:
        odds = opening.tidy(pd.read_csv(f, low_memory=False), "WTA")
    m = pd.read_csv(WTA_SERVE.parent / "atp_matches_clean.csv", low_memory=False, parse_dates=["tourney_date"],
                    usecols=KEY + ["tourney_date", "winner_name", "loser_name", "is_qualifying", "level_source"])
    m = close_reserve(m[(m["level_source"] != "futures") & (m["tourney_date"] >= "2021-12-10")], "tourney_date")
    d = opening.link(odds[odds["start"] >= "2021-12-20"], m)
    d.to_csv(MATCHED, index=False)
    ours = m[to_predict(m) & (m["tourney_date"] >= "2022")].merge(d[[*KEY, "same_winner"]], on=KEY, how="left")
    print(f"Partidos femeninos unidos: {len(d):,} | mismo ganador en las dos fuentes: {d['same_winner'].mean():.2%}")
    print(ours["same_winner"].notna().groupby([ours["tourney_date"].dt.year, ours["level_source"]]).mean().unstack().round(3).to_string())


def train():
    """Predicciones de la red para cada partido femenino, como probabilidad de la ganadora, sin haber visto su año."""
    from predictor.data.build_model_dataset import assign_split
    from predictor.model.neural import NeuralModel, prepare_training
    m = pd.read_csv(TABLES / "atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"])
    data, k, _ = prepare_training(m)
    year, wta = k["tourney_date"].dt.year.to_numpy(), k["is_wta"].to_numpy()
    when = (k["tourney_date"].dt.year + k["tourney_date"].dt.day_of_year / 365.0).to_numpy()
    known = assign_split(k["tourney_date"]) != "reserva"
    learn, parts = known & (k["is_retirement"] == 0).to_numpy(), []
    for period, last in LAST_SEEN.items():
        first, end = PERIODS[period]
        rows, test = np.flatnonzero(learn & (year <= last)), np.flatnonzero(known & wta & (year >= first) & (year <= end))
        net = NeuralModel.fit(data, rows, when, np.flatnonzero(learn & wta & (year <= last)))
        out = k.iloc[test][[*KEY, "level_source", "is_retirement"]].copy()
        parts.append(out.assign(year=year[test], neural=net.winner_proba(data, test, calibrated=False)))
        print(f"Red con partidos hasta {last}: predice {len(test):,} de {period}", flush=True)
    pd.concat(parts).drop_duplicates(KEY).to_csv(PREDICTIONS, index=False)


def signal(d, men):
    """Las demás casas + red con los pesos que tocaban ese año en el circuito masculino: salen de los años anteriores de `men`."""
    columns = lambda t: np.column_stack([early.logit(early.others(t, HOUSE, "open")), early.logit(t["neural"])])
    x, past = columns(d), columns(men)
    full, out = np.isfinite(past).all(axis=1), np.full(len(d), np.nan)
    for year in d["year"].unique():
        now = (d["year"] == year).to_numpy()
        out[now] = early.sigmoid(x[now] @ early.fit(past[full & (men["year"] < year).to_numpy()]))
    return out


def expected(d, b, men):
    """
    Lo que debería ganar cada apuesta según el cierre de Betfair y la red, con los pesos del circuito masculino. Si se gana mucho
    más que eso, la ganancia no sale de lo que sabe la red: hay una fuga o un error en las cuotas.
    """
    x, past = (np.column_stack([early.logit(t["bf_close"]), early.logit(t["neural"])]) for t in (d, men))
    fair = early.sigmoid(x @ early.fit(past[np.isfinite(past).all(axis=1) & (men["year"] >= PERIODS["decidir"][0]).to_numpy()]))
    fair = fair[b.index]
    return pd.Series(np.where(b["profit"] > -1, fair, 1 - fair), index=b.index) * b["odds"] - 1


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    if not MATCHED.exists():
        link_odds()
    if not PREDICTIONS.exists():
        train()
    d = early.table(pd.read_csv(PREDICTIONS), opening.load(MATCHED))
    men = early.table()
    rest, p = early.others(d, HOUSE, "open"), signal(d, men)
    bad = np.logical_or(*suspicious(d[f"{HOUSE}_open"], rest, d[f"{HOUSE}_close"]))
    b, verdict = bets(d, (p, p), MIN_VALUE), []
    say("LA ESTRATEGIA DE APERTURA EN EL TENIS FEMENINO | bet365, las demás casas + red, valor > 10 % | reserva final cerrada")
    say(f"{len(d):,} partidos con cuota; {bad.sum():,} con un precio de apertura sospechoso (S-01)")
    for period in ("decidir", "confirmar"):
        x = during(b, period)
        clean = x[~bad[x.index]]
        verdict.append(passes(x) and passes(clean))
        say(f"\n   {'{}, {}-{}'.format(period, *PERIODS[period]):36s} {HEAD}")
        say(f"   {'todas':36s} {describe(x)}   {'CUMPLE' if passes(x) else 'no cumple'}")
        say(f"   {'sin las sospechosas':36s} {describe(clean)}   {'CUMPLE' if passes(clean) else 'no cumple'}")
        say("     Sin decidir, ya sin las sospechosas:")
        for label, k in (("  WTA", clean["main"]), ("  WTA 125 e ITF de 50.000 o más", ~clean["main"])):
            say(f"   {label:36s} {describe(clean[k])}")
        for year, part in clean.groupby("year"):
            say(f"   {f'  {year}':36s} {describe(part)}")
        fair = expected(d, clean, men)
        k = fair.notna().to_numpy()
        for label, y in (("ganado", clean["profit"]), ("esperado con el cierre de Betfair y la red", fair)):
            mean, half = paired((clean["stake"] * y)[k] / clean["stake"][k].mean(), clean["tourney"][k])
            say(f"     Búsqueda de fugas, {label}: {mean:+.1%} ± {100 * half:.1f}")
        now = d["year"].between(*PERIODS[period]).to_numpy() & np.isfinite(p)
        gain, half = paired(loss(rest[now]) - loss(p[now]), d.loc[now, "tourney_id"])
        say(f"     Lo que añade la red a las demás casas, en log-loss ({now.sum():,} partidos): {gain:+.4f} ± {half:.4f}")
    say("\nUMBRAL (ROI por encima de 0 en los dos periodos, con y sin retiradas y sospechosas): "
        + ("CUMPLE" if all(verdict) else "no cumple"))
    with open(REPORTS / "women_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)          # PyTorch con Python 3.15 en Windows falla al cerrar tras entrenar
