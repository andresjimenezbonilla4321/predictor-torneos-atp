"""
Órdenes en espera en Kalshi con precios históricos (K-09). Solo simulación: no puede apostar.

  python -m predictor.betting.resting_orders       # informe (unos segundos)

clv.py y simulator.py aceptan el precio que haya. Aquí se hace al revés: se pone una orden más barata y se espera a que
alguien la acepte. Se ahorra el diferencial y casi toda la comisión, pero muchas órdenes no se cumplen y las que se
cumplen lo hacen a menudo porque el precio se mueve en contra; la simulación recoge las dos cosas.

  - Cuándo: en la apertura de clv.py, con el mismo cierre estimado (precio + red, ajustado con los meses anteriores).
  - A cuánto: `edge` por debajo de ese valor, por cada jugador, sin cruzarse nunca con el precio de venta.
  - Compra: solo lo negociado después, hasta CLOSE minutos antes de empezar, a un precio por debajo del nuestro. Al mismo
    precio no cuenta: se supone que otros iban delante. Como mucho MAX_CONTRACTS por jugador.
  - Partidos que no se juegan: la red no tiene predicción, así que se pone orden por los dos lados y se les da el peso
    que corresponde a la frecuencia de compra de los demás. Se liquidan al precio que fijó Kalshi.

Entrada : lo mismo que clv.py
Salida  : resting_orders_report.txt
"""
import numpy as np
import pandas as pd

from predictor.betting import clv
from predictor.betting.clv import CLOSE, PRICE_RANGE, fee
from predictor.betting.simulator import GATE_BETS, MAX_CONTRACTS, ratio, unplayed
from predictor.common import REPORTS
from predictor.markets import kalshi

# ------------------------- CONFIGURACIÓN -------------------------
EDGES = (0.02, 0.04, 0.06)                         # se elige con los partidos anteriores a TEST_FROM
TEST_FROM = pd.Timestamp("2026-01-01")
MAKER_FEE = {"atp": 0.25, "challenger": 0.0}       # parte de la comisión normal que paga quien espera
# -----------------------------------------------------------------


def limit_price(p, ask, edge):
    """Precio de la orden en centavos enteros: `edge` por debajo del valor estimado y siempre por debajo de la venta."""
    return min(int(np.floor(100 * (p - edge) + 1e-9)), round(100 * ask) - 1)


def bought(prices, minute, limit, side_a, strict=True, until=CLOSE):
    """Contratos negociados mientras la orden espera a un precio (en centavos, del jugador apostado) que la cumple."""
    total = 0
    for c in prices:
        if until <= c[0] < minute and c[3] is not None:
            price = c[3] if side_a else 100 - c[3]
            total += c[4] * (price < limit - 1e-9 or (not strict and price <= limit + 1e-9))
    return total


def rest(d, p, prices, edge, strict=True, until=CLOSE, maker_fee=MAKER_FEE):
    """Una fila por orden cumplida. d: salida de clv.entries con `payout`; p: probabilidad estimada de A."""
    rows = []
    for x, q in zip(d.itertuples(), p):
        for a in (True, False):
            if np.isnan(q):
                continue
            limit = limit_price(q if a else 1 - q, x.cost_a if a else x.cost_b, edge)
            if not PRICE_RANGE[0] <= limit / 100 <= PRICE_RANGE[1]:
                continue
            n = min(bought(prices[x.event_ticker], x.minute - 1, limit, a, strict, until), MAX_CONTRACTS)
            if n:
                cost = limit / 100 + maker_fee[x.tour] * fee(limit / 100)
                close, payout = (x.close, x.payout) if a else (1 - x.close, 1 - x.payout)
                rows.append((x.tourney_id, x.start, x.tour, n * cost, n * (close - cost), n * (payout - cost)))
    return pd.DataFrame(rows, columns=["tourney_id", "start", "tour", "stake", "clv", "profit"])


def summary(o):
    """Órdenes, dinero invertido, CLV y ROI por dólar con su IC 95 % por torneos."""
    w = o["weight"] if "weight" in o else 1.0
    stake = o["stake"] * w
    return len(o), stake.sum(), ratio(o["clv"] * w, stake, o["tourney_id"]), ratio(o["profit"] * w, stake, o["tourney_id"])


def report(say):
    events, prices = clv.load()
    events["payout"] = events["target"].astype(float)
    d = clv.entries(events, prices)
    p = clv.expected_close(d)
    d, p = d[~np.isnan(p)].reset_index(drop=True), p[~np.isnan(p)]
    test = (d["start"] >= TEST_FROM).to_numpy()

    def line(name, o, n=None):
        if not len(o):
            return
        size, stake, c, r = summary(o)
        say(f"   {name:58s} {n or size:6,d} {stake:9,.0f} $ {c[0]:+7.1%} ± {c[1]:5.1%} {r[0]:+7.1%} ± {r[1]:5.1%}")

    head = f"   {'':58s} {'compras':>6s} {'invertido':>10s} {'CLV':>17s} {'ROI':>16s}"
    say("ÓRDENES EN ESPERA | precios históricos de Kalshi | reserva final cerrada | no apuesta dinero")
    say(f"{len(d):,} partidos, del {d['start'].min():%d-%m-%Y} al {d['start'].max():%d-%m-%Y}. Por dólar invertido, IC 95 % por torneos")
    say(f"\n1) ELEGIR EL MARGEN con los partidos anteriores al {TEST_FROM:%d-%m-%Y}, por CLV total\n{head}")
    total = {}
    for edge in EDGES:
        o = rest(d[~test], p[~test], prices, edge)
        total[edge] = o["clv"].sum()
        line(f"margen de {100 * edge:.0f} centavos", o)
    edge = max(total, key=total.get)
    say(f"   Elegido: {100 * edge:.0f} centavos")

    k, void_prices = unplayed(d["start"].min(), d["start"].max())
    k["tour"] = np.where(k["event_ticker"].str.startswith(kalshi.SERIES["atp"] + "-"), "atp", "challenger")
    voids = clv.entries(k, void_prices)
    void = rest(voids, voids["open"].to_numpy(), void_prices, 0.01)      # orden pegada al precio: el peor caso
    both = rest(d, p, prices, edge)
    void["weight"] = len(both) / len(d) * len(voids) / max(len(void), 1)

    say(f"\n2) PRUEBA, desde el {TEST_FROM:%d-%m-%Y}\n{head}")
    real = both[both["start"] >= TEST_FROM]
    line("órdenes en espera", real)
    line("+ partidos que no se juegan = REALISTA", pd.concat([real.assign(weight=1.0), void[void["start"] >= TEST_FROM]]), len(real))
    for tour, g in real.groupby("tour"):
        line(f"   solo {tour}", g)
    a, b = d[test], p[test]
    line("si también se compra a igual precio", rest(a, b, prices, edge, strict=False))
    line("si se retira la orden 1 hora antes", rest(a, b, prices, edge, until=60))
    line("con la comisión completa en ATP", rest(a, b, prices, edge, maker_fee={"atp": 1.0, "challenger": 0.0}))
    net = d["net"].to_numpy()
    line("control: solo el precio, sin la red", rest(a, clv.expected_close(d, 0 * net)[test], prices, edge))
    for seed in range(3):
        other = clv.expected_close(d, np.random.default_rng(seed).permutation(net))
        line("control: con la red de otro partido", rest(a, other[test], prices, edge))

    everything = pd.concat([both.assign(weight=1.0), void], ignore_index=True)
    _, _, c, r = summary(everything)
    say(f"\n3) PUERTA 3, con todo el periodo\n{head}")
    line("realista, todo el periodo", everything, len(both))
    checks = [(f"{GATE_BETS:,} apuestas", len(both) >= GATE_BETS), ("CLV positivo con IC que excluya el 0", c[0] > c[1]),
              ("ROI no negativo", r[0] >= 0)]
    for name, ok in checks:
        say(f"   {'sí' if ok else 'NO'}  {name}")
    return both, everything


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(t)

    report(say)
    with open(REPORTS / "resting_orders_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
