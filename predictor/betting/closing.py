"""
¿Sirve el precio de cierre como vara de medir? (tarea S-28 de docs/registro.md)

  python -m predictor.betting.closing          # segundos; antes: python -m predictor.betting.women

Para saber si una regla gana hacen falta miles de apuestas, porque ganar o perder tiene mucha suerte. Comparar el precio pagado
con el del cierre tiene mucha menos. Pero solo vale si quien compra más barato que el cierre acaba ganando dinero, y eso es lo que
se comprueba aquí: 1 unidad en la apertura de bet365 a todo lo que pague más de lo justo según el último precio de Betfair.

No es una estrategia: al apostar aún no se conoce el cierre.

Entrada: lo mismo que early.py y women.py | Salida: closing_report.txt
"""
import numpy as np
import pandas as pd

from predictor.betting import early, women
from predictor.betting.audit import suspicious
from predictor.betting.strategy import HOUSE, PERIODS
from predictor.common import REPORTS
from predictor.markets import opening
from predictor.model.evaluate import paired

SIZES = (0, .02, .05, .10, .20, np.inf)          # tramos de ventaja sobre el cierre


def cheaper(d, fair, house=HOUSE):
    """Apuestas de 1 unidad en la apertura, a cada lado que paga más de lo justo según `fair` (probabilidad del ganador al cierre)."""
    out = []
    for side, p, won in (("w", fair, 1), ("l", 1 - fair, 0)):
        odds = d[f"{house}_win_open_{side}"]
        edge = p * odds - 1
        out.append(pd.DataFrame({"year": d["year"], "tourney": d["tourney_id"], "retired": d["is_retirement"] == 1, "odds": odds,
                                 "edge": edge, "profit": won * odds - 1})[edge > 0])
    return pd.concat(out)


def passes(b):
    """Gana, con y sin retiradas, y no se demuestra que gane menos de lo que decía el cierre."""
    end = b[~b["retired"]]
    (m1, h1), (m2, h2) = paired(b["profit"], b["tourney"]), paired(end["profit"], end["tourney"])
    gap, half = paired(b["profit"] - b["edge"], b["tourney"])
    return bool(m1 - h1 > 0 and m2 - h2 > 0 and gap + half >= 0)


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    cell = lambda b: "{:+5.1f} % ± {:4.1f}".format(*(100 * np.array(paired(b["profit"], b["tourney"]))))
    circuits = {"hombres": early.table(), "mujeres": early.table(pd.read_csv(women.PREDICTIONS), opening.load(opening.MATCHED_WTA))}
    verdict = []
    say("¿SE GANA DINERO COMPRANDO MÁS BARATO QUE EL CIERRE? | apertura de bet365 frente al último precio de Betfair, sin margen")
    say("1 unidad por apuesta | IC 95 % por torneos | sin los precios sospechosos de S-01 | reserva final cerrada")
    for name, d in circuits.items():
        d = d[~np.logical_or(*suspicious(d[f"{HOUSE}_open"], early.others(d, HOUSE, "open"), d[f"{HOUSE}_close"]))]
        bets = cheaper(d, d["bf_close"])
        for period in ("decidir", "confirmar"):
            b = early.during(bets, period)
            verdict.append(passes(b))
            say(f"\n   {name}, {PERIODS[period][0]}-{PERIODS[period][1]}: {'CUMPLE' if verdict[-1] else 'no cumple'}")
            say(f"      {'ventaja sobre el cierre':26s} {'n':>7s} {'prometido':>10s} {'ganado':>15s}")
            rows = [("todas", b), ("todas, sin retiradas", b[~b["retired"]])]
            rows += [(f"de {a:.0%} a {z:.0%}" if z < 1 else f"más de {a:.0%}", b[(b["edge"] > a) & (b["edge"] <= z)])
                     for a, z in zip(SIZES, SIZES[1:])]
            for label, g in rows:
                say(f"      {label:26s} {len(g):7,d} {g['edge'].mean():+9.1%} {cell(g):>15s}")
            say(f"      Azar de una apuesta: {b['profit'].std():.2f} al contar lo ganado, {b['edge'].std():.2f} al mirar el cierre")
    say(f"\nUMBRAL (gana en los cuatro grupos y no menos de lo prometido): {'CUMPLE' if all(verdict) else 'no cumple'}")
    with open(REPORTS / "closing_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
