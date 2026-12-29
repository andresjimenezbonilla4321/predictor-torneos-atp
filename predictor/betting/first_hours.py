"""
¿Se podía coger el error de la casa cuando abre? Las reglas de early.py con precios con hora de cinco casas españolas (tarea R-09).

  python -m predictor.betting.first_hours

Regla escrita en el registro antes de medir, con los pesos de cuota y red sacados de datos hasta 2025:
  A  El precio justo es la media de las demás casas abiertas en ese momento (al menos dos, contando Pinnacle) mezclada con la
     red. Se entra si una casa paga más de un 10 % por encima.
  B  Con el precio de una casa y la red se estima el cierre. Se entra si ese cierre da valor.
En las dos: el primer momento con 3 horas o más de antelación en que se cumple y se sigue cumpliendo 15 minutos después en la
misma casa. Se paga ese segundo precio, 1 unidad por partido. Si valen varias casas a la vez, la que más paga de más.

Son los partidos de 2026 que ya se vieron en early.py: no confirma otra vez la ventaja, dice si el precio se podía coger. No se
sabe cuánto dinero admitía, y si OddsPapi tarda en ver un cambio se puede estar comprando un precio que ya no estaba.

Entrada : odds/oddspapi/, lo mismo que spain.py y lo mismo que early.py | Salida: first_hours_report.txt
"""
import numpy as np
import pandas as pd

from predictor.betting import early
from predictor.betting.best_price import SPANISH, both_at, closing
from predictor.betting.spain import SHARP, cell, fair, load, passes, quotes_of, settle
from predictor.common import REPORTS
from predictor.markets.oddspapi import WINNER

ALL = (*SPANISH, SHARP)            # Pinnacle, la última, solo sirve de referencia: no se apuesta en ella
EARLY, HOLD = 180, 15              # minutos de antelación mínima y que tiene que aguantar el precio
LAST_YEAR = 2025                   # los pesos no ven 2026
RULES = {"A": .10, "B": 0.0}       # valor mínimo de cada regla
Z_TWO = 2.2414 / 1.96              # ensancha el IC 95 % para las dos reglas


def weights():
    """Pesos (cuota, red) de cada regla, los de R-05 y R-04 en bet365, con los partidos hasta LAST_YEAR."""
    d = early.table()
    d = d[d["year"] <= LAST_YEAR]
    z = lambda c: early.logit(c)
    a = np.column_stack([z(early.others(d, "b365", "open")), z(d["neural"])])
    b, close = np.column_stack([z(d["b365_open"]), z(d["neural"])]), z(d["avg_close"])
    ok = np.isfinite(b).all(axis=1) & np.isfinite(close)
    return {"A": early.fit(a[np.isfinite(a).all(axis=1)]), "B": early.fit(b[ok], close[ok])}


def snapshots(d, prices, hold=HOLD, houses=ALL):
    """
    Una fila por partido y momento en que cambia algún precio: fila de d, minutos que faltan y los precios de entonces y de
    `hold` minutos después, cada uno como [momento, casa, lado].
    """
    keys, when, now, then = [], [], [], []
    for k, i in zip(d.index, d["id"]):
        times = {q[0] for h in houses for side in quotes_of(prices[i], h, WINNER) for q in side if q[0] >= EARLY}
        t = np.array(sorted(times, reverse=True), dtype=float)
        if len(t):
            keys.append(np.full(len(t), k))
            when.append(t)
            for out, m in ((now, t), (then, t - hold)):
                out.append(np.stack([both_at(prices[i], h, WINNER, m) for h in houses], axis=1))
    return [np.concatenate(x) for x in (keys, when, now, then)]


def values(x, p_net, rule, w, can_bet=len(SPANISH)):
    """
    Cuánto se gana de media por unidad en cada [momento, casa, lado] según una regla; NaN si no se puede calcular. Solo de las
    `can_bet` primeras casas: las demás sirven de referencia.
    """
    n, h, _ = x.shape
    p = fair(x[:, :, 0].ravel(), x[:, :, 1].ravel()).reshape(n, h)
    if rule == "A":
        seen, known = np.nan_to_num(p), ~np.isnan(p)
        rest = known.sum(axis=1, keepdims=True) - known
        p = np.where(rest >= 2, (seen.sum(axis=1, keepdims=True) - seen) / np.maximum(rest, 1), np.nan)
    q = early.sigmoid(w[0] * early.logit(p) + w[1] * early.logit(p_net)[:, None])
    return (np.stack([q, 1 - q], axis=2) * x - 1)[:, :can_bet]


def first_bets(d, snaps, close, rule, w, houses=SPANISH):
    """La primera ocasión de cada partido que sigue HOLD minutos después, y `seen`: en cuántos partidos se vio alguna, aguantara o no."""
    keys, when, now, then = snaps
    p_net = d["p_A"].loc[keys].to_numpy()
    v0, v1 = (np.nan_to_num(values(x, p_net, rule, w, len(houses)), nan=-1) for x in (now, then))
    seen = len(np.unique(keys[(v0 > RULES[rule]).any(axis=(1, 2))]))
    v = np.where((v0 > RULES[rule]) & (v1 > RULES[rule]), v1, -1).reshape(len(keys), -1)
    best, row = v.argmax(axis=1), np.arange(len(keys))
    c = pd.DataFrame({"k": keys, "t": when, "house": best // 2, "side": best % 2, "value": v[row, best],
                      "odds": then[row, best // 2, best % 2]})
    c = c[c["value"] > RULES[rule]].drop_duplicates("k")            # ya van del momento más temprano al más tardío
    e = d.loc[c["k"]]
    extra = pd.DataFrame({"t": c["t"].to_numpy(), "value": c["value"].to_numpy(),
                          "house": [houses[x] for x in c["house"]]}, index=e.index)
    return settle(e, WINNER, c["side"].to_numpy() == 0, c["odds"].to_numpy(), close.loc[c["k"]].to_numpy()).join(extra), seen


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    def row(name, b, wide=1.0):
        end = b[~b["retired"]]
        say(f"      {name:30s} {len(b):6,d} " + (f"{b['odds'].median():6.2f} {cell(b['profit'], b['tourney'], wide):>17s} "
            f"{cell(end['profit'], end['tourney'], wide):>17s} {cell(b['edge'], b['tourney']):>17s}" if len(b) else ""))

    w = weights()
    d, prices = load()
    close = closing(d, prices, WINNER)
    say("¿SE PODÍA COGER EL PRECIO DE APERTURA? | cinco casas españolas | 1 unidad por apuesta | reserva final cerrada")
    say(f"{len(d):,} partidos del cuadro principal, {d['start'].min():%d-%m-%Y} a {d['start'].max():%d-%m-%Y}")
    for h in ALL:
        first = [min(s[0][0] for s in q) / 60 for q in (quotes_of(prices[i], h, WINNER) for i in d["id"]) if all(q)]
        say(f"   {h:12s} {len(first):6,d} partidos" + (f"; el primer precio sale {np.median(first):.0f} horas antes" if first else ""))
    say("ROI con IC 95 % por torneos corregido para 2 pruebas; frente al cierre de Pinnacle, IC 95 %")
    verdict = []
    for hold in (HOLD, 0, 60):
        snaps = snapshots(d, prices, hold)
        say(f"\n{'PAGANDO EL PRECIO DE' if hold else 'SIN ESPERAR,'} {f'{hold} MINUTOS DESPUÉS' if hold else 'AL VERLO'}"
            + (" (decide)" if hold == HOLD else " (informativo)"))
        for rule in RULES:
            b, seen = first_bets(d, snaps, close, rule, w[rule])
            say(f"   Regla {rule}, cuota {w[rule][0]:.2f} + red {w[rule][1]:.2f}, valor > {RULES[rule]:.0%}. "
                f"Se ve en {seen:,} partidos y se llega a apostar en {len(b):,}")
            say(f"      {'':30s} {'n':>6s} {'cuota':>6s} {'ROI':>17s} {'sin retiradas':>17s} {'a Pinnacle':>17s}")
            row("todas", b, Z_TWO)
            if hold == HOLD:
                verdict.append((rule, passes(b, Z_TWO)))
                for tour in ("ATP", "Challenger"):
                    row(f"  {tour}", b[b["tour"] == tour])
                for house in SPANISH:
                    row(f"  {house}", b[b["house"] == house])
                row("  a menos de 24 horas", b[b["t"] <= 24 * 60])
                row("  paga menos de un 20 % de más", b[b["value"] <= .20])
    say("\nUMBRAL (ROI con y sin retiradas, y precio frente a Pinnacle, por encima de 0): "
        + " | ".join(f"regla {r}: {'CUMPLE' if ok else 'no cumple'}" for r, ok in verdict))
    with open(REPORTS / "first_hours_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
