"""
Simulador realista de las apuestas de K-05 con precios históricos de Kalshi. Solo simulación: no puede apostar.

  python -m predictor.betting.simulator       # informe con el ROI sin costes y añadiendo los costes uno a uno (unos segundos)

La estrategia es la de clv.py: entrar pronto cuando la red espera que el precio suba más de lo que cuesta. Aquí, además:
  - Retraso: se mira cada POLL minutos y la orden llega DELAY minutos después.
  - Orden con límite: nunca se paga más de lo que deja el cierre estimado en cero tras la comisión.
  - Límites: solo se compran contratos que de verdad cambiaron de manos a un precio aceptable en los WINDOW minutos
    siguientes, y como mucho MAX_CONTRACTS por partido. Kalshi no publica cuánto había en venta en cada momento.
  - Partidos que no se juegan: se liquidan al precio que fijó Kalshi. Si alguien se retira durante el partido, cobra
    quien pasa de ronda, como en Kalshi.

Entrada : lo mismo que clv.py
Salida  : simulator_report.txt
"""
import json

import numpy as np
import pandas as pd

from predictor.betting import clv
from predictor.betting.clv import MAX_SPREAD, MIN_MINUTES, PRICE_RANGE, fee, opening, price_at, two_sided
from predictor.common import REPORTS, close_reserve
from predictor.markets import kalshi

# ------------------------- CONFIGURACIÓN -------------------------
POLL = 5                 # cada cuántos minutos se mira el mercado
DELAY = 1                # minutos entre decidir y que llegue la orden
WINDOW = 30              # minutos que la orden sigue abierta
MAX_CONTRACTS = 100      # por partido (cada contrato paga 1 $)
GATE_BETS = 1000         # apuestas que pide la puerta 3
# -----------------------------------------------------------------


def limit_price(p):
    """Precio más alto (en centavos enteros) al que p sigue cubriendo la comisión. 0 si ninguno."""
    cents = np.arange(1, 100) / 100
    return np.where(np.isnan(p), 0, (cents[None, :] + fee(cents[None, :]) < np.asarray(p)[:, None]).sum(axis=1)) / 100


def polled_opening(prices, free, poll=POLL):
    """Primera vez que se mira el mercado y se puede entrar, o None."""
    first = opening(prices, free)
    if first is None:
        return None
    for m in range(int(first // poll) * poll, MIN_MINUTES - 1, -poll):
        c = price_at(prices, m)
        if c and two_sided(c) and c[2] - c[1] <= MAX_SPREAD:
            return m
    return None


def filled(prices, minute, limit, side_a, window=WINDOW):
    """Contratos negociados en los `window` minutos siguientes a un precio que nuestra orden aceptaba."""
    def fits(c):
        return c[3] is not None and ((c[3] if side_a else 100 - c[3]) <= 100 * limit + 1e-9)
    return sum(c[4] for c in prices if minute - window <= c[0] < minute and fits(c))


def signals(events, prices, poll=POLL, delay=DELAY):
    """Partidos con el precio visto al mirar (`open`) y el que hay al llegar la orden (`ask_a`, `ask_b`)."""
    rows = {}
    for r in events.itertuples():
        p = prices[r.event_ticker]
        m = polled_opening(p, r.free, poll)
        if m is not None and two_sided(price_at(p, m - delay)):
            seen, now = price_at(p, m), price_at(p, m - delay)
            rows[r.Index] = (m, (seen[1] + seen[2]) / 200, now[2] / 100, 1 - now[1] / 100)
    return events.join(pd.DataFrame.from_dict(rows, orient="index", columns=["minute", "open", "ask_a", "ask_b"]), how="inner")


def orders(d, p):
    """Una orden como mucho por partido: el lado cuyo precio visto deja más margen respecto al cierre estimado."""
    out = []
    for a in (True, False):
        side = p if a else 1 - p
        seen = d["open"] if a else 1 - d["open"]
        x = d.assign(side_a=a, limit=limit_price(side), ask=d["ask_a"] if a else d["ask_b"], edge=side - seen,
                     final=d["close"] if a else 1 - d["close"], payout=d["payout"] if a else 1 - d["payout"])
        out.append(x[(x["limit"] > seen) & x["limit"].between(*PRICE_RANGE)])
    out = pd.concat(out)
    return out.sort_values("edge").drop_duplicates("event_ticker", keep="last").sort_values("start")


def execute(o, prices, capped=True):
    """Precio pagado y contratos de cada orden. Sin capped, se compran MAX_CONTRACTS si el precio cabe en el límite."""
    now = o["ask"] <= o["limit"] + 1e-9
    o = o.assign(price=np.where(now, o["ask"], o["limit"]))
    if capped:
        n = [min(MAX_CONTRACTS, filled(prices[r.event_ticker], r.minute - DELAY, r.limit, r.side_a)) for r in o.itertuples()]
    else:
        n = np.where(now, MAX_CONTRACTS, 0)
    o = o.assign(contracts=n)
    return o[(o["contracts"] > 0) & (o["price"] >= PRICE_RANGE[0])]


def ratio(gain, stake, groups):
    """Ganancia por dólar invertido, con el semiancho de su IC 95 % por torneos."""
    gain, stake = np.asarray(gain, dtype=float), np.asarray(stake, dtype=float)
    r = gain.sum() / stake.sum()
    s = pd.Series(gain - r * stake).groupby(np.asarray(groups)).sum()
    return r, 1.96 * np.sqrt((s ** 2).sum() * len(s) / max(len(s) - 1, 1)) / stake.sum()


def summary(o, spread=True, fees=True):
    """CLV y ROI por dólar. Sin spread se paga el punto medio visto; sin fees no hay comisión."""
    price = o["price"] if spread else np.where(o["side_a"], o["open"], 1 - o["open"])
    cost = price + (fee(price) if fees else 0)
    w = o["contracts"] * o.get("weight", 1.0)
    return {"n": len(o), "stake": (cost * w).sum(), "profit": ((o["payout"] - cost) * w).sum(),
            "clv": ratio((o["final"] - cost) * w, cost * w, o["tourney_id"]),
            "roi": ratio((o["payout"] - cost) * w, cost * w, o["tourney_id"])}


def unplayed(first, last, open_reserve=False):
    """Partidos que no se jugaron, con lo que pagó Kalshi al jugador A (`payout`) y sus precios."""
    k = kalshi._read("markets.csv.gz").sort_values("ticker").drop_duplicates("event_ticker")
    matches = kalshi._read("matches.csv.gz")[["event_ticker", "start", "tournament"]]
    k = k[~k["result"].isin(["yes", "no"])].merge(matches, on="event_ticker")
    k["start"] = pd.to_datetime(k["start"], format="ISO8601").dt.tz_localize(None)
    k["payout"] = pd.to_numeric(k["settlement_value_dollars"])
    k = close_reserve(k[k["payout"].notna() & (k["start"] >= first) & (k["start"] <= last)], "start", open_reserve)
    prices = {}
    for tour in ("atp", "challenger"):
        for line in kalshi._lines(tour):
            d = json.loads(line)
            prices[d["event"]] = sorted(d["prices"], key=lambda c: -c[0])
    k = k[k["event_ticker"].isin(prices)].reset_index(drop=True)
    return k.assign(free=np.inf, tourney_id=k["tournament"], close=k["payout"]), prices


def unplayed_bets(played, o, capped=True):
    """
    La red no tiene predicción para los partidos que no se jugaron, así que se apuesta a los dos lados con el peso que
    corresponde a la frecuencia con que se apuesta en los demás.
    """
    k, prices = unplayed(o["start"].min(), o["start"].max())
    d = signals(k, prices)
    sides = []
    for a in (True, False):
        ask = d["ask_a"] if a else d["ask_b"]
        sides.append(d.assign(side_a=a, ask=ask, limit=ask, final=d["close"] if a else 1 - d["close"],
                              payout=d["payout"] if a else 1 - d["payout"]))
    b = pd.concat(sides, ignore_index=True)
    b = b[b["ask"].between(*PRICE_RANGE)]
    rate = len(o) / (played["start"].between(o["start"].min(), o["start"].max())).sum()
    return execute(b, prices, capped=False).assign(weight=rate / 2 * (o["contracts"].mean() / MAX_CONTRACTS if capped else 1)), len(d)


def report(say):
    events, prices = clv.load()
    events["payout"] = events["target"].astype(float)
    fast = signals(events, prices, poll=1)
    d = signals(events, prices)
    base = execute(orders(fast, clv.expected_close(fast)), prices, capped=False)
    slow = execute(orders(d, clv.expected_close(d)), prices, capped=False)
    real = execute(orders(d, clv.expected_close(d)), prices)
    voids, n_voids = unplayed_bets(d, real)
    everything = pd.concat([real.assign(weight=1.0), voids], ignore_index=True)

    say("SIMULADOR REALISTA | precios históricos de Kalshi | reserva final cerrada | no apuesta dinero")
    say(f"{len(d):,} partidos jugados y {n_voids} que no se jugaron, del {real['start'].min():%d-%m-%Y} al {real['start'].max():%d-%m-%Y}")
    say("\n1) DEL PAPEL A LA REALIDAD. Por dólar invertido, IC 95 % por torneos; cada fila añade un coste a la anterior")
    say(f"   {'':52s} {'apuestas':>8s} {'invertido':>10s} {'CLV':>16s} {'ROI':>16s} {'ganancia':>9s}")

    def line(name, s, n=None):
        say(f"   {name:52s} {n or s['n']:8,d} {s['stake']:8,.0f} $ {s['clv'][0]:+7.1%} ± {s['clv'][1]:5.1%} "
            f"{s['roi'][0]:+7.1%} ± {s['roi'][1]:5.1%} {s['profit']:+7,.0f} $")

    line("sin costes (punto medio, siempre se compra)", summary(base, spread=False, fees=False))
    line("+ diferencial", summary(base, fees=False))
    line("+ comisión", summary(base))
    line(f"+ retraso (se mira cada {POLL} min) y orden con límite", summary(slow))
    line(f"+ límites (solo lo negociado en {WINDOW} min)", summary(real))
    final = summary(everything)
    line("+ partidos que no se juegan = REALISTA", final, len(real))

    say("\n2) LA MISMA SIMULACIÓN REALISTA, POR PARTES (sin los partidos que no se juegan)")
    parts = [("ATP", real["tour"] == "atp"), ("Challenger", real["tour"] == "challenger")]
    parts += [(str(q), real["start"].dt.to_period("Q") == q) for q in sorted(real["start"].dt.to_period("Q").unique())]
    for name, mask in parts:
        if mask.sum() >= 20:
            line(name, summary(real[mask]))
    wide = orders(d, clv.expected_close(d, np.random.default_rng(0).permutation(d["net"])))
    line("con la red barajada", summary(execute(wide, prices)))

    say("\n3) PUERTA 3")
    clv_mean, roi_mean = final["clv"], final["roi"]
    checks = [(f"{GATE_BETS:,} apuestas", len(real) >= GATE_BETS, f"{len(real):,}"),
              ("CLV positivo con IC que excluya el 0", clv_mean[0] > clv_mean[1], "{:+.1%} ± {:.1%}".format(*clv_mean)),
              ("ROI no negativo", roi_mean[0] >= 0, "{:+.1%} ± {:.1%}".format(*roi_mean))]
    for name, ok, value in checks:
        say(f"   {'sí' if ok else 'NO'}  {name}: {value}")
    say(f"   Puerta 3: {'SUPERADA' if all(c[1] for c in checks) else 'NO SUPERADA'}")
    return real, everything


def main():
    lines = []

    def say(t):
        print(t, flush=True)
        lines.append(t)

    report(say)
    with open(REPORTS / "simulator_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
