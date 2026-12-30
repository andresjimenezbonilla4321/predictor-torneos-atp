"""
¿Se equivoca la casa cuando abre? Red + cuota de apertura, 2015 - 7 jun. 2026, ATP y Challenger
(tareas R-02, R-04, R-05 y R-10 de docs/registro.md).

  python -m predictor.betting.early             # ≈ 1 minuto; antes: python -m predictor.markets.opening

Cuatro preguntas:
  R-02  ¿Añade algo la red a la cuota? Log-loss de cuota + red frente a la cuota sola.
  R-04  Con la apertura y la red se estima el cierre, y se apuesta en la apertura si ese cierre da valor.
  R-05  Se apuesta en una casa si paga más de lo justo según las demás, con o sin la red.
  R-10  ¿Gana cuota + red en Betfair Exchange, al último precio y pagando comisión?

Nada mira al futuro: cada año lo predice una red entrenada con años anteriores, y los pesos de cuota y red salen también solo
de los años anteriores. Se elige con 2016-2021, se decide con 2022-2023 y se confirma con 2024 - 7 jun. 2026.

Es un ejercicio: el archivo no dice a qué hora salió cada apertura ni cuánto dinero admitía, y las casas limitan a quien gana.

Entrada : odds/opening/matched.csv.gz, predictions_yearly.csv y predictions_neural.csv | Salida: early_report.txt
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from predictor.common import REPORTS, TABLES, close_reserve
from predictor.markets.compare_odds import remove_margin
from predictor.markets.opening import KEY, load
from predictor.model.evaluate import loss, paired

HOUSES = {"b365": "bet365", "lad": "Ladbrokes", "uni": "Unibet"}      # Betfair solo sirve de referencia en el cierre
STAGES = {"open": "apertura", "close": "cierre"}
FIRST_BET = 2016                          # 2015 solo sirve para ajustar los primeros pesos
PERIODS = {"elegir": (2016, 2021), "decidir": (2022, 2023), "confirmar": (2024, 2026)}
MIN_VALUES = (0, .02, .05, .10)           # valor mínimo para apostar; se elige con el primer periodo
COMMISSION = (.05, .02)                   # de Betfair, sobre lo ganado: con la primera se decide; la otra solo informa
MIN_BETS = 300                            # con menos apuestas no se elige una opción
Z_TWO, Z_THREE, Z_FOUR = 2.2414 / 1.96, 2.3940 / 1.96, 2.4977 / 1.96     # ensanchan el IC 95 % para 2, 3 y 4 pruebas


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ------------------------------- datos -------------------------------
def predictions():
    """Predicciones de redes que no habían visto ese año, siempre como probabilidad del ganador."""
    old = pd.read_csv(TABLES / "predictions_yearly.csv")
    n = close_reserve(pd.read_csv(TABLES / "predictions_neural.csv"), "match_date")
    n = n[n["split"] == "test"]
    a_won = n["target"].to_numpy() == 1
    new = n[["tourney_id", "level_source", "round", "is_retirement"]].assign(
        year=pd.to_datetime(n["match_date"]).dt.year, neural=np.where(a_won, n["prob_A"], 1 - n["prob_A"]),
        winner_id=np.where(a_won, n["player_A_id"], n["player_B_id"]), loser_id=np.where(a_won, n["player_B_id"], n["player_A_id"]))
    cols = ["year", "level_source", "is_retirement", "neural", *KEY]
    return pd.concat([old[cols], new[cols]], ignore_index=True).dropna(subset=["neural"]).drop_duplicates(KEY)


def table(neural=None, odds=None):
    """Una fila por partido, desde el lado del ganador: red, cuotas y probabilidad sin margen de cada casa (casa_momento) y su media."""
    neural, odds = predictions() if neural is None else neural, load() if odds is None else odds
    d = neural.merge(odds, on=KEY, how="inner", validate="one_to_one").sort_values("year", kind="stable").reset_index(drop=True)
    for stage in STAGES:
        for h in (*HOUSES, "bf"):
            w = f"{h}_win_{stage}_w"
            if w in d:
                ok = d[w].notna()
                d.loc[ok, f"{h}_{stage}"] = remove_margin(d.loc[ok, w], d.loc[ok, f"{h}_win_{stage}_l"])
        d[f"avg_{stage}"] = d[[f"{h}_{stage}" for h in HOUSES]].mean(axis=1)
    return d


# ------------------------------- pesos -------------------------------
def fit(x, target=None):
    """
    Pesos de una mezcla en logit, sin término fijo para que dé lo mismo mirar a un jugador que al otro. x: una columna por
    señal, desde el lado del ganador. Sin target aprende quién gana; con target, a parecerse a ese otro logit.
    """
    if target is not None:
        return np.linalg.lstsq(x, target, rcond=None)[0]
    return minimize(lambda w: np.logaddexp(0, -x @ w).mean(), np.full(x.shape[1], 1 / x.shape[1]),
                    jac=lambda w: -(x * sigmoid(-x @ w)[:, None]).mean(axis=0), method="BFGS").x


def forward(columns, years, target=None):
    """Probabilidad del ganador con los pesos de los años anteriores al de cada partido; NaN si falta alguna señal."""
    x, years = np.column_stack([logit(c) for c in columns]), np.asarray(years)
    t = None if target is None else logit(target)
    full = np.isfinite(x).all(axis=1)
    use = full if t is None else full & np.isfinite(t)
    out = np.full(len(x), np.nan)
    for year in range(FIRST_BET, years.max() + 1):
        past, now = use & (years < year), full & (years == year)
        if past.any() and now.any():
            out[now] = sigmoid(x[now] @ fit(x[past], None if t is None else t[past]))
    return out


def others(d, house, stage):
    """Media de las demás casas, sin margen. Hacen falta al menos dos."""
    x = d[[f"{h}_{stage}" for h in (*HOUSES, "bf") if h != house and f"{h}_{stage}" in d]]
    return x.mean(axis=1).where(x.notna().sum(axis=1) >= 2)


# ------------------------------- apuestas -------------------------------
def bets(d, p, house, stage, min_value=0.0, commission=0.0):
    """
    Una fila por apuesta de 1 unidad donde p (probabilidad del ganador) × cuota - 1 supera min_value.
    clv: lo que paga de más frente al cierre medio sin margen. La comisión se resta de lo ganado, y value ya la cuenta.
    """
    p, out = np.asarray(p, dtype=float), []
    for side, q, close, won in (("w", p, d["avg_close"], 1), ("l", 1 - p, 1 - d["avg_close"], 0)):
        odds = 1 + (d[f"{house}_win_{stage}_{side}"] - 1) * (1 - commission)
        value = q * odds - 1
        out.append(pd.DataFrame({"year": d["year"], "tourney": d["tourney_id"], "main": d["level_source"] == "main",
                                 "retired": d["is_retirement"] == 1, "odds": odds, "value": value, "profit": won * odds - 1,
                                 "clv": close * odds - 1})[value > min_value])
    return pd.concat(out)


def during(b, period):
    return b[b["year"].between(*PERIODS[period])]


def lower(b):
    """Extremo bajo del IC 95 % del ROI, para elegir; con pocas apuestas no se elige."""
    if len(b) < MIN_BETS:
        return -np.inf
    mean, half = paired(b["profit"], b["tourney"])
    return mean - half


def passes(b, wide):
    """ROI (con y sin retiradas) y CLV por encima de 0, con el IC corregido por el número de pruebas."""
    c = b[b["clv"].notna()]
    cells = [(b["profit"], b["tourney"]), (b.loc[~b["retired"], "profit"], b.loc[~b["retired"], "tourney"]), (c["clv"], c["tourney"])]
    return all(mean - half * wide > 0 for mean, half in (paired(*x) for x in cells))


def describe(b, wide=1.0):
    if b["tourney"].nunique() < 5:
        return f"{len(b):6,d}  muy pocas"
    c = b[b["clv"].notna()]
    cell = lambda v, t: "{:+5.1f} % ± {:4.1f}".format(*(100 * np.array(paired(v, t)) * (1, wide)))
    return (f"{len(b):6,d} {b['odds'].median():6.2f}  {cell(b['profit'], b['tourney'])}  "
            f"{cell(b.loc[~b['retired'], 'profit'], b.loc[~b['retired'], 'tourney'])}  {cell(c['clv'], c['tourney'])}")


NO_RETIRED = "En 2018-2021 no hay partidos con retirada: la tabla de entrenamiento los quita. En los años que deciden, sí están."
HEAD = f"{'n':>6s} {'cuota':>6s}  {'ROI':>14s}  {'sin retiradas':>14s}  {'CLV':>14s}"


# ------------------------------- informe -------------------------------
def adds_report(say, d):
    say("\n1) R-02: ¿AÑADE ALGO LA RED A LA CUOTA? Mejora de log-loss de cuota + red sobre la cuota sola")
    d = d[d[["avg_open", "avg_close"]].notna().all(axis=1)]
    for stage, name in STAGES.items():
        price = d[f"avg_{stage}"]
        gain = pd.Series(loss(forward([price], d["year"])) - loss(forward([price, d["neural"]], d["year"])), index=d.index)
        w = fit(np.column_stack([logit(price), logit(d["neural"])]))
        say(f"   {name.capitalize()}: pesos con todos los años, cuota {w[0]:.2f} y red {w[1]:.2f}")
        late = d["year"] >= 2022
        for label, k in (("2018-2021", d["year"].between(2018, 2021)), ("2022 - jun. 2026 (decide)", late),
                         ("   principal", late & (d["level_source"] == "main")), ("   Challenger", late & (d["level_source"] != "main"))):
            mean, half = paired(gain[k], d.loc[k, "tourney_id"])
            say(f"      {label:28s} {k.sum():7,d} partidos   {mean:+.5f} ± {half * Z_TWO:.5f}")


def early_report(say, d):
    say("\n2) R-04: APOSTAR EN LA APERTURA SI EL CIERRE ESTIMADO DA VALOR (IC corregido para 3 casas al decidir y confirmar)")
    say(f"   {'':34s} {HEAD}")
    for h, house in HOUSES.items():
        p = forward([d[f"{h}_open"], d["neural"]], d["year"], target=d["avg_close"])
        found = {v: bets(d, p, h, "open", v) for v in MIN_VALUES}
        best = max(MIN_VALUES, key=lambda v: lower(during(found[v], "elegir")))
        say(f"   {house}, valor > {best:.0%}")
        verdict(say, found[best], Z_THREE)


def outlier_report(say, d):
    say("\n3) R-05: UNA CASA PAGA MÁS DE LO JUSTO SEGÚN LAS DEMÁS (IC corregido para 4 formas al decidir y confirmar)")
    say(f"   {'':34s} {HEAD}")
    for stage, name in STAGES.items():
        for net in (False, True):
            found = {}
            for h in HOUSES:
                fair = others(d, h, stage)
                p = forward([fair, d["neural"]], d["year"]) if net else fair.where(d["year"] >= FIRST_BET)
                found |= {(h, v): bets(d, p, h, stage, v) for v in MIN_VALUES}
            h, v = max(found, key=lambda k: lower(during(found[k], "elegir")))
            say(f"   {name}, {'las demás + red' if net else 'solo las demás'}: {HOUSES[h]}, valor > {v:.0%}")
            verdict(say, found[h, v], Z_FOUR)


def exchange_report(say, d):
    say(f"\n4) R-10: BETFAIR EXCHANGE, ÚLTIMO PRECIO + RED, después de una comisión del {COMMISSION[0]:.0%} (decide el ROI, no el CLV)")
    say(f"   {'':34s} {HEAD}")
    p = forward([d["bf_close"], d["neural"]], d["year"])
    found = {v: bets(d, p, "bf", "close", v, COMMISSION[0]) for v in MIN_VALUES}
    best = max(MIN_VALUES, key=lambda v: lower(during(found[v], "elegir")))
    for v, b in found.items():
        say(f"      {f'elegir 2016-2021, valor > {v:.0%}':31s} {describe(during(b, 'elegir'))}{'   elegido' if v == best else ''}")
    for c in COMMISSION:
        b = bets(d, p, "bf", "close", best, c)
        for period, name in (("decidir", "2022-2023"), ("confirmar", "2024 - jun. 2026")):
            say(f"      {f'{name}, comisión {c:.0%}':31s} {describe(during(b, period))}")
            for label, k in (("   principal", True), ("   Challenger", False)):
                g = during(b, period)
                say(f"      {label:31s} {describe(g[g['main'] == k])}")


def verdict(say, b, wide):
    """Las tres etapas de una regla ya elegida. Solo se confirma lo que ha superado la decisión."""
    say(f"      {'elegir 2016-2021':31s} {describe(during(b, 'elegir'))}")
    chosen = during(b, "decidir")
    ok = passes(chosen, wide)
    say(f"      {'decidir 2022-2023':31s} {describe(chosen, wide)}   {'CUMPLE' if ok else 'no cumple'}")
    if ok:
        last = during(b, "confirmar")
        say(f"      {'confirmar 2024 - jun. 2026':31s} {describe(last, wide)}   {'CUMPLE' if passes(last, wide) else 'no cumple'}")
        for label, k in (("   principal", last["main"]), ("   Challenger", ~last["main"])):
            say(f"      {label:31s} {describe(last[k])}")


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    d = table()
    say("LA CASA CUANDO ABRE | 1 unidad por apuesta | IC 95 % por torneos | reserva final cerrada")
    say(f"{len(d):,} partidos con predicción y cuota, {d['year'].min()} - 7 jun. {d['year'].max()}")
    adds_report(say, d)
    early_report(say, d)
    outlier_report(say, d)
    exchange_report(say, d)
    say("\nSin modelo, a los dos jugadores en la apertura, 2022-2023:")
    for h, house in HOUSES.items():
        say(f"   {house:34s} {describe(during(bets(d, np.full(len(d), .5), h, 'open', -1), 'decidir'))}")
    say("\nNo prueba que se pudiera cobrar: falta saber cuánto dura ese precio y cuánto dinero admite (R-09).")
    with open(REPORTS / "early_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
