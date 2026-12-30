"""
¿La ganancia de la estrategia sale de precios de verdad o de errores del archivo de cuotas? (tarea S-01 de docs/registro.md)

  python -m predictor.betting.audit          # ≈ 1 minuto, sin GPU; antes: python -m predictor.markets.opening

Busca aperturas de bet365 que no cuadran y repite la estrategia de strategy.py (R-08) sin esos partidos:
  Cambiada de lado   Da otro favorito que las demás casas y, dada la vuelta, encaja el doble de bien.
  Aislada            Está muy lejos de las demás casas al abrir y también de lo que la propia bet365 pagaba al cierre.
Quitar por el cierre es ir en contra de la estrategia: también se van aciertos de verdad.

Entrada : lo mismo que early.py | Salida: audit_report.txt
"""
import numpy as np
import pandas as pd

from predictor.betting import early
from predictor.betting.strategy import HEAD, HOUSE, PERIODS, bets, describe, during, passes
from predictor.common import REPORTS

MIN_VALUE = .10                          # el de R-08
FAR = .7                                 # en logit: un 50 % pasaría a ser un 67 %
BANDS = (.10, .15, .20, .30, np.inf)
BEST = .01                               # parte de las apuestas que más ganan que se quita para ver si todo depende de ellas


def suspicious(opened, rest, closed):
    """(cambiada de lado, aislada) por partido. Todo son probabilidades del mismo jugador; si falta algo, no es sospechosa."""
    z, r, c = (np.asarray(early.logit(np.asarray(p, dtype=float))) for p in (opened, rest, closed))
    with np.errstate(invalid="ignore"):
        swapped = (z * r < 0) & (np.abs(z + r) < np.abs(z - r) / 2)
        alone = (np.abs(z - r) > FAR) & (np.abs(z - c) > FAR)
    return swapped, alone


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    d = early.table()
    d = d[d["year"].between(PERIODS["elegir"][0], PERIODS["confirmar"][1])].reset_index(drop=True)
    rest = early.others(d, HOUSE, "open")
    swapped, alone = suspicious(d[f"{HOUSE}_open"], rest, d[f"{HOUSE}_close"])
    full = early.table()                                                  # los pesos aprenden de todos los años anteriores
    p = early.forward([early.others(full, HOUSE, "open"), full["neural"]], full["year"])
    p = p[full["year"].between(d["year"].min(), d["year"].max()).to_numpy()]
    b = bets(d, (p, p), MIN_VALUE)
    bad = pd.Series(swapped | alone, index=d.index)
    say("¿SON DE VERDAD LOS PRECIOS DE LA ESTRATEGIA? | apertura de bet365, las demás casas + red, valor > 10 % | reserva final cerrada")
    say(f"Aperturas sospechosas en {len(d):,} partidos: {swapped.sum():,} cambiadas de lado y {alone.sum():,} aisladas")
    verdict = []
    for period in ("decidir", "confirmar"):
        x = during(b, period)
        clean = x[~bad.loc[x.index].to_numpy()]
        say(f"\n   {'{}, {}-{}'.format(period, *PERIODS[period]):36s} {HEAD}")
        say(f"   {'todas':36s} {describe(x)}")
        say(f"   {'solo las sospechosas':36s} {describe(x[bad.loc[x.index].to_numpy()])}")
        verdict.append(passes(clean))
        say(f"   {'sin las sospechosas':36s} {describe(clean)}   {'CUMPLE' if verdict[-1] else 'no cumple'}")
        say("     Sin decidir, ya sin las sospechosas:")
        for low, high in zip(BANDS, BANDS[1:]):
            label = f"  valor de {low:.0%} a {high:.0%}" if np.isfinite(high) else f"  valor de más de {low:.0%}"
            part = clean[clean["value"].between(low, high, inclusive="left")]
            share = (part["stake"] * part["profit"]).sum() / (clean["stake"] * clean["profit"]).sum()
            say(f"   {label:36s} {describe(part)}   {share:.0%} del beneficio")
        for year, part in clean.groupby("year"):
            say(f"   {f'  {year}':36s} {describe(part)}")
        gain = clean["stake"] * clean["profit"]
        say(f"   {f'  sin el {BEST:.0%} que más gana':36s} {describe(clean[gain.rank(ascending=False) > BEST * len(clean)])}")
    say(f"\nUMBRAL (sin las sospechosas, ROI por encima de 0 en los dos periodos): {'CUMPLE' if all(verdict) else 'no cumple'}")
    with open(REPORTS / "audit_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
