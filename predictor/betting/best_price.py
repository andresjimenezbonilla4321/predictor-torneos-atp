"""
¿Y si se puede elegir la casa? El mejor precio de cinco casas con licencia en España frente a lo justo según Pinnacle (tarea V-07).

  python -m predictor.betting.best_price

Sin modelo. Regla escrita en el registro antes de ver los precios: el primer momento, entre 24 horas y 30 minutos antes de
empezar, en que la mejor cuota abierta supera la justa de Pinnacle y en esa misma casa sigue por encima 5 minutos después. Se
paga la de esos 5 minutos después, 1 unidad por partido y mercado. Si pasa a la vez con los dos jugadores, el que pague más.

Es un ejercicio: no se sabe cuánto dinero admitía cada precio, las casas limitan a quien gana, y si OddsPapi tarda en ver un
cambio se puede estar comprando un precio que ya no estaba.

Entrada : odds/oddspapi/ (oddspapi.py) y lo mismo que spain.py
Salida  : best_price_report.txt
"""
import numpy as np
import pandas as pd

from predictor.betting.spain import (BEFORE, FIRST, HOLD, MARKETS, SHARP, cell, fair, load, pair_at, passes, quotes_of,
                                     settle)
from predictor.common import REPORTS
from predictor.markets.oddspapi import HOUSES

SPANISH = tuple(h for h in HOUSES if h != SHARP)
Z_TWO = 2.2414 / 1.96              # ensancha el IC 95 % para los dos mercados (Bonferroni: 2,5 % cada uno)
ODD_VALUE = 1.20                   # por encima de esto (un 20 % más de lo justo) puede ser un error que la casa anula
LATER = (15, 60)                   # minutos después a los que se mira si la ocasión sigue


def prices_at(quotes, minutes):
    """Como spain.price_at, para muchos momentos a la vez y sin la antigüedad."""
    if not len(quotes):
        return np.full(len(minutes), np.nan)
    q = np.asarray(quotes, dtype=float)
    i = np.searchsorted(-q[:, 0], -np.asarray(minutes, dtype=float), side="right") - 1
    return np.where((i >= 0) & (q[i, 2] > 0), q[i, 1], np.nan)


def both_at(houses, house, market, minutes):
    """Las dos cuotas de una casa en cada momento, una columna por lado; NaN las dos si falta una."""
    x = np.column_stack([prices_at(q, minutes) for q in quotes_of(houses, house, market)])
    return np.where(np.isnan(x).any(axis=1, keepdims=True), np.nan, x)


def table(d, prices, market):
    """Una fila por partido y momento en que cambia algún precio: cuotas de las cinco casas y de Pinnacle, y las de HOLD minutos después."""
    keys, when, now, then, sharp = [], [], [], [], []
    for k, i in zip(d.index, d["id"]):
        h = prices[i]
        times = {q[0] for house in (*SPANISH, SHARP) for side in quotes_of(h, house, market) for q in side} if SHARP in h else set()
        t = sorted({x for x in times if BEFORE <= x <= FIRST} | ({FIRST} if any(x > FIRST for x in times) else set()), reverse=True)
        if not t:
            continue
        t = np.array(t, dtype=float)
        keys.append(np.full(len(t), k))
        when.append(t)
        now.append(np.stack([both_at(h, house, market, t) for house in SPANISH], axis=1))
        then.append(np.stack([both_at(h, house, market, t - HOLD) for house in SPANISH], axis=1))
        sharp.append(np.hstack([both_at(h, SHARP, market, t), both_at(h, SHARP, market, t - HOLD)]))
    return [np.concatenate(x) for x in (keys, when, now, then, sharp)] if keys else None


def best_bets(d, prices, market, close):
    """Las apuestas de V-07, con la casa, los minutos que faltaban, cuánto paga sobre lo justo y si seguía ahí más tarde."""
    got = table(d, prices, market)
    if got is None:
        return pd.DataFrame()
    keys, when, now, then, sharp = got
    p = [fair(sharp[:, 0], sharp[:, 1]), fair(sharp[:, 2], sharp[:, 3])]
    value, house, row = [], [], np.arange(len(keys))
    for side in (0, 1):
        q0, q1 = (x if side == 0 else 1 - x for x in p)
        best = np.where(np.isnan(now[:, :, side]), -1, now[:, :, side]).argmax(axis=1)
        v0, v1 = q0 * now[row, best, side], q1 * then[row, best, side]
        value.append(np.where((v0 > 1) & (v1 > 1), v1, 0))
        house.append(best)
    side = (value[1] > value[0]).astype(int)
    v, h = np.where(side == 0, *value), np.where(side == 0, *house)
    c = pd.DataFrame({"k": keys, "t": when, "side": side, "house": h, "value": v, "odds": then[row, h, side]})
    c = c[c["value"] > 0].drop_duplicates("k")            # ya van del momento más temprano al más tardío
    e = d.loc[c["k"]]
    extra = pd.DataFrame({"t": c["t"].to_numpy(), "value": c["value"].to_numpy(), "house": [SPANISH[x] for x in c["house"]]}, index=e.index)
    for m in LATER:
        extra[f"after_{m}"] = [still_there(prices[i], SPANISH[x], market, t - m, s)
                               for i, x, t, s in zip(e["id"], c["house"], c["t"], c["side"])]
    return settle(e, market, c["side"].to_numpy() == 0, c["odds"].to_numpy(), close.loc[c["k"]].to_numpy()).join(extra)


def still_there(houses, house, market, minute, side):
    """1 si a falta de `minute` minutos esa casa seguía pagando más de lo justo; NaN si el partido ya había empezado."""
    if minute <= 0:
        return np.nan
    p = fair(*([x] for x in pair_at(houses, SHARP, market, minute)[:2]))[0]
    return float((p if side == 0 else 1 - p) * pair_at(houses, house, market, minute)[side] > 1)


def closing(d, prices, market):
    """Probabilidad justa de A según la última cuota de Pinnacle antes de empezar."""
    x = np.array([pair_at(prices[i], SHARP, market, 0)[:2] for i in d["id"]])
    return pd.Series(fair(x[:, 0], x[:, 1]), index=d.index)


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    def row(name, b):
        if b.empty:
            return say(f"   {name:34s} {0:6d}")
        end = b[~b["retired"]]
        say(f"   {name:34s} {len(b):6,d} {b['odds'].median():6.2f} {cell(b['profit'], b['tourney'], Z_TWO):>16s} "
            f"{cell(end['profit'], end['tourney'], Z_TWO):>16s} {cell(b['edge'], b['tourney']):>16s} "
            + " ".join(f"{b[f'after_{m}'].mean():8.0%}" for m in LATER))

    d, prices = load()
    say("EL MEJOR PRECIO DE CINCO CASAS ESPAÑOLAS | 1 unidad por apuesta | reserva final cerrada")
    say(f"{len(d):,} partidos del cuadro principal, {d['start'].min():%d-%m-%Y} a {d['start'].max():%d-%m-%Y}")
    say("ROI con IC 95 % por torneos corregido para 2 pruebas; frente al cierre de Pinnacle, IC 95 % sin corregir")
    verdict = []
    for market, label in MARKETS.items():
        say(f"\n{label.upper()}")
        for house in (SHARP, *SPANISH):
            x = np.array([pair_at(prices[i], house, market, BEFORE)[:2] for i in d["id"]])
            ok = ~np.isnan(x[:, 0])
            say(f"   {house:12s} {ok.sum():6,d} partidos con precio 30 minutos antes"
                + (f", margen {np.median((1 / x[ok]).sum(axis=1) - 1):.1%}" if ok.any() else ""))
        b = best_bets(d, prices, market, closing(d, prices, market))
        if b.empty:
            continue
        sane = b[b["value"] <= ODD_VALUE]
        say(f"   {'':34s} {'n':>6s} {'cuota':>6s} {'ROI':>16s} {'sin retiradas':>16s} {'a Pinnacle':>16s}  a los 15 a los 60")
        row("todas", b)
        row(f"sin las que pagan > {ODD_VALUE - 1:.0%} de más", sane)
        for tour in ("ATP", "Challenger"):
            row(f"    {tour}", b[b["tour"] == tour])
        for house in SPANISH:
            row(f"    {house}", b[b["house"] == house])
        row("    pagan > 2 % de más", b[b["value"] > 1.02])
        row("    faltando más de 6 h", b[b["t"] > 360])
        verdict.append(f"   {label:12s} {'CUMPLE' if passes(b, Z_TWO) and passes(sane, Z_TWO) else 'no cumple'}")
    say("\nUMBRAL: ROI corregido > 0 con y sin retiradas, y mejor precio que el cierre de Pinnacle; lo mismo sin los precios raros")
    say("(las líneas de detalle no cuentan)")
    for v in verdict:
        say(v)
    with open(REPORTS / "best_price_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
