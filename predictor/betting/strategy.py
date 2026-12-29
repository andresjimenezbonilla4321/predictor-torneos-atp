"""
La estrategia completa, sobre el papel: qué se apuesta, dónde, cuándo y cuánto (tarea R-08 del README).

  python -m predictor.betting.strategy          # ≈ 5 minutos, sin GPU; antes: python -m predictor.markets.opening

Junta lo que ha funcionado por separado:
  Qué     Ganador del partido, ATP y Challenger, cuando la casa paga de más según una de estas señales: los árboles de R-03, las
          demás casas con la red (R-05), las dos a la vez o su media.
  Dónde   bet365: la única casa del archivo en la que se cumplieron R-03, R-04 y R-05.
  Cuándo  En su precio de apertura.
  Cuánto  Un cuarto de Kelly con los topes de B-03: como mucho un 0,25 % del capital por apuesta y un 5 % por día.

La señal y el valor mínimo se eligen con 2018-2021, se deciden con 2022-2023 y se confirman con 2024 - 7 jun. 2026. Esos años ya
se miraron al medir cada pieza, así que no es una prueba nueva: dice cuánto suman juntas, no confirma otra vez la ventaja.

Entrada : lo mismo que correction.py | Salida: strategy_report.txt
"""
import numpy as np
import pandas as pd

from predictor.betting import correction, early
from predictor.betting.staking import fractions
from predictor.common import REPORTS
from predictor.markets.opening import KEY, load
from predictor.model.evaluate import paired

HOUSE = "b365"
MIN_VALUES = (.05, .10, .15)
PERIODS = correction.PERIODS


def signals(d):
    """Probabilidad del ganador según cada señal. `both` solo ve valor si lo ven las dos: usa la más prudente para cada lado."""
    trees = early.sigmoid(correction.yearly(d))
    rest = early.forward([early.others(d, HOUSE, "open"), d["neural"]], d["year"])
    mean = early.sigmoid((early.logit(trees) + early.logit(rest)) / 2)
    return {"árboles": (trees, trees), "las demás casas + red": (rest, rest), "la media de las dos": (mean, mean),
            "las dos a la vez": (np.minimum(trees, rest), np.maximum(trees, rest))}


def bets(d, p, min_value):
    """
    Una fila por apuesta, en el orden en que empiezan los partidos. p: (la prudente si se apuesta por el ganador, la prudente si
    se apuesta por el perdedor). `stake` es la parte del capital de ese día.
    """
    win, lose = (early.bets(d, q, HOUSE, "open", min_value) for q in p)
    b = pd.concat([win[win["profit"] > -1], lose[lose["profit"] == -1]])
    b = b.join(d["start"].rename("when")).sort_values("when", kind="stable")
    return b.assign(stake=fractions((b["value"] + 1) / b["odds"], b["odds"], b["when"].dt.date))


def roi(b, wide=1.0):
    """Beneficio por unidad apostada, con lo que se arriesga en cada una, y medio IC 95 % por torneos."""
    if b["tourney"].nunique() < 5 or not b["stake"].sum():
        return np.nan, np.nan
    mean, half = paired(b["stake"] * b["profit"] / b["stake"].mean(), b["tourney"])
    return mean, half * wide


def passes(b, wide=1.0):
    """El umbral del README: ROI por encima de 0, con y sin retiradas."""
    return all(m - h > 0 for m, h in (roi(b, wide), roi(b[~b["retired"]], wide)))


def bank(b):
    """Capital al final de cada día, empezando en 1, y la peor caída desde un máximo."""
    day = 1 + (b["stake"] * b["profit"]).groupby(b["when"].dt.date).sum()
    c = np.r_[1, day.cumprod()]
    return c[-1], (1 - c / np.maximum.accumulate(c)).max()


def during(b, period):
    return b[b["year"].between(*PERIODS[period])]


def choose(found):
    """La opción con el mejor extremo bajo del ROI en el primer periodo; con pocas apuestas no se elige."""
    def low(b):
        mean, half = roi(b)
        return mean - half if len(b) >= early.MIN_BETS else -np.inf
    return max(found, key=lambda k: low(during(found[k], "elegir")))


# ------------------------------- informe -------------------------------
HEAD = (f"{'n':>6s} {'al mes':>6s} {'cuota':>5s} {'gana':>5s}  {'ROI':>14s}  {'sin retiradas':>14s}  {'CLV':>14s}  "
        f"{'capital':>7s} {'caída':>5s}")


def describe(b):
    if b["tourney"].nunique() < 5:
        return f"{len(b):6,d}  muy pocas"
    cell = lambda x: "{:+5.1f} % ± {:4.1f}".format(*(100 * np.array(x)))
    c = b[b["clv"].notna()]
    months = (b["when"].max() - b["when"].min()).days / 30.4
    end, fall = bank(b)
    return (f"{len(b):6,d} {len(b) / months:6.0f} {b['odds'].median():5.2f} {(b['profit'] > 0).mean():5.0%}  {cell(roi(b))}  "
            f"{cell(roi(b[~b['retired']]))}  {cell(paired(c['clv'], c['tourney']))}  {end - 1:+7.0%} {fall:5.0%}")


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    d = correction.table().merge(load()[[*KEY, "start"]], on=KEY, how="left", validate="one_to_one")
    found = {(name, v): bets(d, p, v) for name, p in signals(d).items() for v in MIN_VALUES}
    best = choose(found)
    say("LA ESTRATEGIA COMPLETA, SOBRE EL PAPEL | apertura de bet365 | un cuarto de Kelly con topes | reserva final cerrada")
    say("IC 95 % por torneos. Capital: lo que habría crecido en ese periodo; caída: la peor desde un máximo\n")
    say(f"   {'elegir, 2018-2021':36s} {HEAD}")
    for (name, v), b in found.items():
        say(f"   {f'{name}, > {v:.0%}':36s} {describe(during(b, 'elegir'))}{'   elegida' if (name, v) == best else ''}")
    for period in ("decidir", "confirmar"):
        b = during(found[best], period)
        ok = passes(b)
        say(f"\n   {'{}, {}-{}'.format(period, *PERIODS[period]):36s} {describe(b)}   {'CUMPLE' if ok else 'no cumple'}")
        for label, k in (("  principal", b["main"]), ("  Challenger", ~b["main"])):
            say(f"   {label:36s} {describe(b[k])}")
        if not ok:
            break
    say("\nEs una simulación: nadie ha apostado a estos precios, y falta que se puedan coger a tiempo (R-09).")
    with open(REPORTS / "strategy_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
