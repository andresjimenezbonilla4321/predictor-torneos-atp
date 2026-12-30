"""
Órdenes en papel en Kalshi con partidos nuevos (tarea V-08 de docs/registro.md). No apuesta dinero ni necesita cuenta.

  python -m predictor.betting.forward_kalshi              # baja precios, pone los datos al día y actualiza el informe
  python -m predictor.betting.forward_kalshi --no-update  # solo el informe, con lo ya descargado

Desde España no se puede apostar en Kalshi: esto solo dice si la ventaja de K-09 y S-16 existe. La regla, los pesos y la red se
fijaron el 30-12-2026, antes de que empezara, y no se cambian. Solo cuentan torneos que empiezan el 1 de enero de 2027 o después:
la reserva final sigue cerrada. De los partidos anteriores solo se lee a qué hora empezaron, para saber si alguien seguía jugando.

Se decide dos veces, con las primeras compras por fecha: el precio a las 200 y la ganancia a las 600. Lo demás es informativo.

Entrada : data/raw/kalshi/, data/live/ (live.py), models/papel_2027/
Salida  : forward_kalshi_report.txt
"""
import argparse
import json

import numpy as np
import pandas as pd

from predictor.betting import clv, forward
from predictor.betting.resting_orders import MAKER_FEE, rest, summary
from predictor.betting.simulator import unplayed
from predictor.common import REPORTS
from predictor.markets import kalshi

START = pd.Timestamp("2027-01-01")
WEIGHTS = np.array([.6654, .3457])          # precio de apertura y red, con partidos hasta el 7 de junio de 2026
EDGE = 0.10
PRICE_AT, PROFIT_AT = 200, 600              # compras a las que se decide el precio y la ganancia
TOURS = ("atp", "challenger")


def load(ours, others, first=START, until=None):
    """
    Partidos de torneos que empiezan en `first` o después, con la red y el precio de cierre, y todos sus precios. ours y others:
    salida de forward.games. until: solo para ensayar con partidos ya conocidos.
    """
    e = kalshi.load_events(TOURS, open_reserve=True)
    e["free"] = clv.minutes_free(e)          # antes de quitar nada: el partido anterior puede ser de otro torneo
    e = e[(e["start"] >= first) & (e["start"] < (until or pd.Timestamp("2100")))].reset_index(drop=True)
    e["pos"] = kalshi.match_events(e, others)
    e = e[e["pos"] >= 0].drop_duplicates("pos").reset_index(drop=True)
    e = pd.concat([e.drop(columns="round"), others.loc[e["pos"], clv.KEY].reset_index(drop=True)], axis=1)
    e = e.merge(ours[[*clv.KEY, "p_w"]], on=clv.KEY)
    e["net"] = clv.logit(np.where(e["target"] == 1, e["p_w"], 1 - e["p_w"]))
    e["payout"] = e["target"].astype(float)
    wanted, prices, close = set(e["event_ticker"]), {}, {}
    for tour in TOURS:
        for line in kalshi._lines(tour):
            d = json.loads(line)
            if d["event"] in wanted:
                p = sorted(d["prices"], key=lambda c: -c[0])
                last = clv.price_at(p, clv.CLOSE)
                if last and clv.two_sided(last):
                    prices[d["event"]], close[d["event"]] = p, (last[1] + last[2]) / 200
    e["close"] = e["event_ticker"].map(close).astype(float)
    return e.dropna(subset=["close"]).sort_values(["start", "event_ticker"]).reset_index(drop=True), prices


def expected(d):
    """Cierre estimado con los pesos fijos: ningún partido de la prueba los mueve."""
    return clv.sigmoid(np.column_stack([clv.logit(d["open"]), d["net"]]) @ WEIGHTS)


def voids(first, last, allowed):
    """Órdenes en partidos que no se jugaron, a los dos lados y pegadas al precio (el peor caso), y cuántos partidos son."""
    k, prices = unplayed(first, last, open_reserve=True)
    k["tour"] = np.where(k["event_ticker"].str.startswith(kalshi.SERIES["atp"] + "-"), "atp", "challenger")
    k = clv.entries(k[k["tournament"].isin(allowed)], prices)
    return rest(k, k["open"].to_numpy(), prices, 0.01), len(k)


def realistic(o, n_games, void, n_voids):
    """Las compras y, con el peso que les toca, los partidos que no se jugaron."""
    if not len(void):
        return o.assign(weight=1.0)
    return pd.concat([o.assign(weight=1.0), void.assign(weight=len(o) / n_games * n_voids / len(void))], ignore_index=True)


def orders(d, prices, edge=EDGE, maker_fee=MAKER_FEE):
    return rest(d, expected(d), prices, edge, maker_fee=maker_fee).sort_values("start", kind="stable").reset_index(drop=True)


def until_bet(o, n, d, allowed):
    """Lo que se había visto al hacer la compra número n: esas compras y los partidos sin jugar hasta ese día."""
    x = o.head(n)
    last = x["start"].iloc[-1]
    return realistic(x, (d["start"] <= last).sum(), *voids(d["start"].min(), last, allowed))


def decision(o, seen):
    """Las dos decisiones del registro, o cuánto falta. seen(n): lo que había hasta la compra n."""
    out = []
    for name, n, column in (("precio", PRICE_AT, 2), ("ganancia", PROFIT_AT, 3)):
        if len(o) < n:
            out.append(f"{name}: van {len(o):,} compras de {n:,}; todavía no se decide")
            continue
        mean, half = summary(seen(n))[column]
        out.append(f"{name}, con las primeras {n:,}: {mean:+.1%} ± {half:.1%} -> {'CUMPLE' if mean - half > 0 else 'no cumple'}")
    return out


def report(d, prices, say):
    d = clv.entries(d, prices).reset_index(drop=True)
    allowed = set(d["tournament"])
    say(f"{len(d):,} partidos con precio de entrada: {d['tour'].value_counts().to_dict()}")
    say("Por dólar invertido, IC 95 % por torneos")
    o = orders(d, prices)
    if not len(o):
        say("Todavía no se ha cumplido ninguna orden")
        return o
    void, n_voids = voids(d["start"].min(), d["start"].max(), allowed)
    say(f"\n   {'':42s} {'compras':>7s} {'invertido':>11s} {'precio':>17s} {'ganancia':>17s}")

    def row(name, x, n):
        if n:
            _, stake, c, r = summary(x)
            say(f"   {name:42s} {n:7,d} {stake:9,.0f} $ {c[0]:+8.1%} ± {c[1]:6.1%} {r[0]:+8.1%} ± {r[1]:6.1%}")

    row("la regla (la que decide)", realistic(o, len(d), void, n_voids), len(o))
    for tour in TOURS:
        row(f"  solo {tour}", o[o["tour"] == tour], int((o["tour"] == tour).sum()))
    row("  sin las 10 que más ganan", o.sort_values("profit").iloc[:-10], max(len(o) - 10, 0))
    full = orders(d, prices, maker_fee={"atp": 1.0, "challenger": 1.0})
    row("con la comisión completa", full, len(full))
    six = orders(d, prices, .06)
    row("margen de 6 centavos (K-09)", realistic(six, len(d), void, n_voids), len(six))
    say("\nDECISIONES")
    for text in decision(o, lambda n: until_bet(o, n, d, allowed)):
        say(f"   {text}")
    say("\nEl papel no prueba que nuestras órdenes se hubieran cumplido. Desde España no se puede apostar en Kalshi.")
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-update", action="store_true", help="no baja nada: usa lo que ya hay")
    args = ap.parse_args()
    if pd.Timestamp.now(tz="UTC").tz_localize(None) < START:
        raise SystemExit(f"La prueba empieza el {START:%d-%m-%Y}")
    if not args.no_update:
        from predictor.data import live
        kalshi.update()                      # primero los precios: el nivel según la casa de cada jugador también los usa
        for problem in live.update():
            print(f"Aviso: {problem}")
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    ours, others = forward.games(False, forward.network(False), first=START, calibrated=False)
    if ours is None:
        raise SystemExit("Todavía no hay partidos de torneos que empiecen en 2027")
    d, prices = load(ours, others)
    if d.empty:
        raise SystemExit("Todavía no hay partidos nuevos terminados y con precio en Kalshi")
    say("ÓRDENES EN PAPEL EN KALSHI CON PARTIDOS NUEVOS (V-08) | sin dinero | reserva final cerrada")
    report(d, prices, say)
    with open(REPORTS / "forward_kalshi_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
