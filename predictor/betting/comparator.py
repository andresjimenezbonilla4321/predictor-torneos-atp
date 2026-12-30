"""
Comparador de cuotas: en qué casa se cobra más con la misma apuesta (tareas P-01 y P-02 de docs/registro.md). No apuesta.

  python -m predictor.betting.comparator     # cuánto se gana comparando, con los precios con hora de enero a junio de 2026

`compare` es lo que usa la pantalla «Comparador» de la web. Lo demás mide si sirve, con la regla escrita antes en el registro: se
elige la casa que más paga LOOK minutos antes de cobrar el precio, y se cuenta lo que esa misma casa paga entonces.

Entrada : odds/oddspapi/ (oddspapi.py) | Salida: comparator_report.txt
"""
from itertools import combinations

import numpy as np
import pandas as pd

from predictor.betting.best_price import SPANISH, both_at
from predictor.betting.spain import SHARP, fair, pair_at
from predictor.common import REPORTS
from predictor.markets.oddspapi import PRICES, PRICES_WTA, WINNER, link, load_fixtures, load_prices, our_matches
from predictor.model.evaluate import paired

LOOK = 5                           # minutos entre que se mira y se cobra
BEFORE = (30, 360)                 # minutos antes de empezar: el primero decide y el segundo informa
MIN_HOUSES = 3
WORTH = 0.02                       # lo que tiene que pagar de más para que merezca la pena


def compare(odds):
    """
    Una fila por jugador (0 y 1) con las casas que más y menos pagan, sus cuotas y la media. odds: {casa: (cuota de A, cuota de B)};
    las casas sin las dos cuotas, o con alguna que no llega a 1, no cuentan. None si no queda ninguna.
    """
    good = {h: q for h, q in odds.items() if all(x is not None and np.isfinite(x) and x > 1 for x in q)}
    if not good:
        return None
    rows = []
    for side in (0, 1):
        q = {h: x[side] for h, x in good.items()}
        best = max(q.values())
        rows.append({"best": best, "where": [h for h, x in q.items() if x == best], "worst": min(q.values()),
                     "mean": float(np.mean(list(q.values()))), "houses": len(q)})
    return pd.DataFrame(rows)


def read_odds(text):
    """'1,85' o '1.85' -> 1.85. NaN si está vacía o no es una cuota."""
    try:
        q = float(str(text or "").strip().replace(",", "."))
    except ValueError:
        return np.nan
    return q if np.isfinite(q) and q > 1 else np.nan


def margin(a, b):
    """Lo que se queda la casa de cada euro si se apuesta a los dos lados en proporción a lo que pagan."""
    return 1 - 1 / (1 / a + 1 / b)


def load(wta):
    """Partidos del cuadro principal con precios, y sus precios."""
    matches = our_matches(wta)
    d = link(load_fixtures(wta=wta), matches)
    prices = load_prices(PRICES_WTA if wta else PRICES)
    d = d[d["id"].isin(prices)].reset_index(drop=True)
    return d.assign(tourney=matches["tourney_id"].to_numpy()[d["row"]]), prices


def table(d, prices, minute):
    """Cuotas [partido, casa, lado] al mirar y al cobrar, y la probabilidad justa de cada lado al cierre de Pinnacle."""
    x = np.array([[both_at(prices[i], h, WINNER, [minute + LOOK, minute]) for h in SPANISH] for i in d["id"]])
    p = fair(*np.array([pair_at(prices[i], SHARP, WINNER, 0)[:2] for i in d["id"]]).T)
    return x[:, :, 0], x[:, :, 1], np.column_stack([p, 1 - p])


def paid(look, pay, houses=slice(None)):
    """Lo que paga al cobrar la casa que más pagaba al mirar, [partido, lado]; NaN si no había ninguna o si la ha quitado."""
    look, pay = look[:, houses], pay[:, houses]
    best = np.where(np.isnan(look), -1, look).argmax(axis=1)
    return np.where(np.isnan(look).all(axis=1), np.nan, np.take_along_axis(pay, best[:, None], axis=1)[:, 0])


def mean(x, groups):
    """(media, semiancho del IC 95 % por torneos, partidos) de la media de los dos lados de cada partido."""
    x = pd.DataFrame(x).mean(axis=1)
    ok = x.notna().to_numpy()
    return (*paired(x[ok].to_numpy(), np.asarray(groups)[ok]), int(ok.sum()))


def measure(name, d, prices, say):
    """El informe de un circuito. Devuelve si cumple el umbral."""
    verdict = None
    for minute in BEFORE:
        look, pay, p = table(d, prices, minute)
        ok = np.minimum(*((~np.isnan(x[:, :, 0])).sum(axis=1) for x in (look, pay))) >= MIN_HOUSES
        look, pay, p, t = look[ok], pay[ok], p[ok], d["tourney"].to_numpy()[ok]
        best = paid(look, pay)
        m, half, n = mean(best / np.nanmean(pay, axis=1) - 1, t)
        say(f"\n{name}, {minute} minutos antes: {n:,} partidos con {MIN_HOUSES} casas o más")
        worst = mean(best / np.nanmin(pay, axis=1) - 1, t)[0]
        say(f"   la mejor paga {m:+.1%} ± {half:.1%} más que la media, y {worst:+.1%} más que la peor")
        if verdict is None:
            verdict = m - half > WORTH
            say(f"   {'CUMPLE' if verdict else 'no cumple'}: se pedía más de un {WORTH:.0%} con todo el intervalo")
        say("   De cada 100 € apostados a ciegas, lo que se espera perder o ganar, y con la mejor casa en los mismos partidos:")
        top = np.nanmax(look, axis=1, keepdims=True)
        first = (look == top) / (look == top).sum(axis=1, keepdims=True)
        for k, house in enumerate(SPANISH):
            mine = pay[:, k] * p - 1
            same = np.where(np.isnan(mine), np.nan, best * p - 1)
            if (~np.isnan(mine[:, 0])).sum() < 100:
                continue
            a, b = mean(mine, t), mean(same, t)
            say(f"      {house:12s} {a[2]:6,d} partidos  {100 * a[0]:+5.1f} ± {100 * a[1]:.1f} €"
                f"   con la mejor {100 * b[0]:+5.1f} ± {100 * b[1]:.1f} €"
                f"   es la que más paga en el {np.nanmean(first[~np.isnan(look[:, k, 0]), k]):.0%}")
        for size in range(1, len(SPANISH) + 1):
            options = {c: mean(paid(look, pay, list(c)) * p - 1, t) for c in combinations(range(len(SPANISH)), size)}
            options = {c: v for c, v in options.items() if v[2] >= .9 * max(o[2] for o in options.values())}
            c = max(options, key=lambda c: options[c][0])
            say(f"      con {size}: {100 * options[c][0]:+5.1f} ± {100 * options[c][1]:.1f} €  ({', '.join(SPANISH[k] for k in c)})")
    return verdict


def main():
    lines = []

    def say(text=""):
        print(text, flush=True)
        lines.append(text)

    say("CUÁNTO SE GANA COMPARANDO CASAS (P-01) | cinco casas con licencia en España | reserva final cerrada")
    say(f"Se elige la que más paga y se cobra lo que esa misma casa paga {LOOK} minutos después. IC 95 % por torneos")
    ok = [measure(name, *load(wta), say) for name, wta in (("HOMBRES", False), ("MUJERES", True))]
    say(f"\nP-01: {'CUMPLE' if all(ok) else 'no cumple'}")
    say("No se sabe cuánto dinero admitía cada precio, y OddsPapi puede tardar en ver un cambio.")
    with open(REPORTS / "comparator_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
