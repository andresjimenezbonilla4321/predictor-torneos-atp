"""
¿Dura el precio de salida de bet365 lo bastante para cogerlo? La regla de R-08 con precios con hora (tarea R-12 de docs/registro.md).

  python -m predictor.betting.bet365        # antes: python -m predictor.markets.oddspapi

Es la bet365 internacional: de la española no hay histórico. Regla escrita en el registro antes de ver resultados:
  - El precio justo es la media de las demás casas abiertas en ese momento (al menos dos, con Pinnacle) mezclada con la red.
  - Primer momento, con 3 horas o más de antelación, en que bet365 paga más de un 10 % por encima y lo sigue pagando 15 minutos
    después. Se paga ese segundo precio, 1 unidad por partido.
Además, sin decidir con ello: cuánto dura el precio de apertura que da el archivo de R-01 en las apuestas de R-08.

Entrada : odds/oddspapi/ y lo mismo que early.py | Salida: bet365_report.txt
"""
import numpy as np
import pandas as pd

from predictor.betting import early
from predictor.betting.best_price import SPANISH, closing
from predictor.betting.first_hours import EARLY, HOLD, RULES, first_bets, snapshots, weights
from predictor.betting.spain import KEY, SHARP, cell, load, passes, quotes_of
from predictor.common import REPORTS
from predictor.markets.oddspapi import ABROAD, ABROAD_FROM, DIR, WINNER

ALL = (ABROAD, *SPANISH, SHARP)            # solo se apuesta en la primera; las demás dan el precio justo


def lasted(quotes, odds):
    """(minutos de antelación con que se vio por primera vez una cuota >= odds, minutos que duró); None si no se vio abierta."""
    seen = None
    for t, price, is_open in quotes:
        good = is_open and price >= odds - 1e-9
        if seen is None and good:
            seen = t
        elif seen is not None and not good:
            return seen, seen - t
    return None if seen is None else (seen, seen)


def archive_bets(d, prices, w):
    """Las apuestas de R-08 en estos partidos y cuánto duró en OddsPapi el precio de apertura que da el archivo."""
    t = early.table()
    t = t[t["year"] == 2026].reset_index(drop=True)
    p = early.sigmoid(w[0] * early.logit(early.others(t, "b365", "open")) + w[1] * early.logit(t["neural"]))
    rows, ours = [], d.set_index(KEY)
    for won, q, side in ((1, p, "w"), (0, 1 - p, "l")):
        odds = t[f"b365_win_open_{side}"]
        for i in np.flatnonzero(np.nan_to_num(q * odds - 1, nan=-1) > RULES["A"]):
            key = tuple(t.loc[i, KEY])
            if key in ours.index:
                m = ours.loc[key]
                quotes = quotes_of(prices[m["id"]], ABROAD, WINNER)[0 if (m["target"] == 1) == (won == 1) else 1]
                rows.append((key[0], odds[i], lasted(quotes, odds[i]) if len(quotes) else "sin precios"))
    return pd.DataFrame(rows, columns=["tourney", "odds", "lasted"])


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    def row(name, b):
        end = b[~b["retired"]]
        say(f"   {name:32s} {len(b):5,d} " + (f"{b['odds'].median():6.2f} {cell(b['profit'], b['tourney']):>17s} "
            f"{cell(end['profit'], end['tourney']):>17s} {cell(b['edge'], b['tourney']):>17s}" if len(b) else ""))

    w = weights()["A"]
    d, prices = load(DIR / "signals_r12.csv")
    d = d[d["start"] >= ABROAD_FROM].reset_index(drop=True)
    covered = [all(len(q) for q in quotes_of(prices[i], ABROAD, WINNER)) for i in d["id"]]
    close = closing(d, prices, WINNER)
    say("¿DURA EL PRECIO DE SALIDA DE BET365? | la internacional | 1 unidad por apuesta | reserva final cerrada")
    say(f"{len(d):,} partidos del cuadro principal, {d['start'].min():%d-%m-%Y} a {d['start'].max():%d-%m-%Y}; "
        f"{sum(covered):,} con precios de bet365. Cuota {w[0]:.2f} + red {w[1]:.2f}, valor > {RULES['A']:.0%}, {EARLY} minutos o más antes")
    say(f"   {'IC 95 % por torneos':32s} {'n':>5s} {'cuota':>6s} {'ROI':>17s} {'sin retiradas':>17s} {'a Pinnacle':>17s}")
    ok = None
    for hold in (HOLD, 0, 5, 60):
        b, seen = first_bets(d, snapshots(d, prices, hold, ALL), close, "A", w, (ABROAD,))
        row(f"precio de {hold} minutos después" if hold else "sin esperar", b)
        say(f"      se ve en {seen:,} partidos y se llega a apostar en {len(b):,}")
        if hold == HOLD:
            ok = passes(b, 1)
            for tour in ("ATP", "Challenger"):
                row(f"   {tour}", b[b["tour"] == tour])
    a = archive_bets(d, prices, w)
    with_prices = a[a["lasted"].map(lambda x: not isinstance(x, str))]
    found = with_prices[with_prices["lasted"].notna()]
    say(f"\nLAS APUESTAS DE R-08 EN ESTOS PARTIDOS (informativo): {len(a):,}; con precios de bet365 en OddsPapi, {len(with_prices):,}")
    if len(found):
        t0, long = (np.array([x[i] for x in found["lasted"]]) for i in (0, 1))
        say(f"   El precio de apertura del archivo se vio en {len(found):,}, de mediana {np.median(t0) / 60:.1f} horas antes")
        say(f"   Duró {np.median(long):.0f} minutos de mediana; 15 o más, el {np.mean(long >= 15):.0%}; "
            f"60 o más, el {np.mean(long >= 60):.0%}")
    say(f"\nUMBRAL (ROI con y sin retiradas, y precio frente a Pinnacle, por encima de 0): {'CUMPLE' if ok else 'no cumple'}")
    with open(REPORTS / "bet365_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
