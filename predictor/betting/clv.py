"""
Precio de apertura frente al de cierre en Kalshi, y CLV de entrar pronto (K-05).

  python -m predictor.betting.clv             # informe (unos segundos)
  python -m predictor.betting.clv --train     # antes, reentrena la red para 2024, 2025 y 2026 con los años anteriores (≈ 14 min con GPU)

CLV = precio de cierre / lo pagado - 1, donde lo pagado incluye el diferencial y la comisión. Es solo simulación.

  - Apertura: primer minuto con un diferencial de 5 centavos o menos, al menos 1 hora antes de empezar y con el partido
    anterior de los dos jugadores ya terminado (si no, la red sabría un resultado que aún no existía).
  - Cierre: punto medio 5 minutos antes de empezar.
  - Cada mes se estima el cierre con el precio de apertura y la red, ajustando solo con los meses anteriores. Se apuesta
    si el cierre estimado supera lo que se paga un minuto después.

Entrada : data/raw/kalshi/, atp_matches_clean.csv y predictions_prices.csv (--train)
Salida  : clv_report.txt
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from predictor.common import REPORTS, TABLES
from predictor.markets import kalshi
from predictor.model.evaluate import WORKERS, _init_worker, paired, _run_year

# ------------------------- CONFIGURACIÓN -------------------------
YEARS = (2024, 2026)          # el último se corta en la reserva final
PREDICTIONS = "predictions_prices.csv"
MAX_SPREAD = 5                # centavos
MIN_MINUTES = 60              # la entrada más tardía, en minutos antes del inicio
CLOSE = 5                     # minutos antes del inicio
MATCH_LENGTH = 240            # minutos que se dan por ocupados desde que empieza el partido anterior
PRICE_RANGE = (0.10, 0.90)
MIN_TRAIN = 100               # partidos para el primer ajuste
KEY = ["tourney_id", "round", "winner_id", "loser_id"]
# -----------------------------------------------------------------


def fee(price):
    """Comisión de Kalshi por contrato de 1 $."""
    return 0.07 * price * (1 - price)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def two_sided(c):
    """¿Hay compra y venta en este registro?"""
    return None not in c[1:3] and 0 < c[1] < c[2] < 100


def price_at(prices, minute):
    """Registro vigente a `minute` minutos del inicio: el último anterior. `prices` va del más antiguo al más reciente."""
    past = [c for c in prices if c[0] >= minute]
    return past[-1] if past else None


def opening(prices, free=np.inf, hold=0):
    """
    Primer minuto (antes del inicio) en que se puede entrar, o None. `free`: minuto desde el que los dos jugadores han
    terminado su partido anterior. `hold`: minutos seguidos que debe llevar el diferencial por debajo del máximo.
    """
    since = None
    for i, c in enumerate(prices):
        until = prices[i + 1][0] if i + 1 < len(prices) else 0
        if not two_sided(c) or c[2] - c[1] > MAX_SPREAD:
            since = None
            continue
        since = c[0] if since is None else since
        m = min(c[0], since - hold, free)
        if m >= MIN_MINUTES and m > until:
            return m
    return None


def minutes_free(events):
    """Minutos antes del inicio en que ha terminado el partido anterior de los dos jugadores (infinito si no consta)."""
    d = pd.concat([events[["event_ticker", "start", f"player_{s}"]].set_axis(["event", "start", "player"], axis=1) for s in "AB"])
    d = d.sort_values("start")
    d["previous"] = d.groupby("player")["start"].shift()
    last = events["event_ticker"].map(d.groupby("event")["previous"].max())
    return ((events["start"] - last).dt.total_seconds() / 60 - MATCH_LENGTH).fillna(np.inf)


def load():
    """Partidos con red y precio de cierre (tabla) y todos sus precios, del más antiguo al más reciente (dict por evento)."""
    e = kalshi.load_events()
    e["free"] = minutes_free(e)
    m = pd.read_csv(TABLES / "atp_matches_clean.csv", low_memory=False, parse_dates=["tourney_date"])
    m = m[(m["tourney_date"] >= e["start"].min() - pd.Timedelta(days=30)) & (m["level_source"] != "futures")].reset_index(drop=True)
    e["pos"] = kalshi.match_events(e, m)
    e = e[e["pos"] >= 0].drop_duplicates("pos").reset_index(drop=True)
    e = pd.concat([e.drop(columns="round"), m.loc[e["pos"], KEY].reset_index(drop=True)], axis=1)
    e = e.merge(pd.read_csv(TABLES / PREDICTIONS)[KEY + ["neural"]].drop_duplicates(KEY), on=KEY)
    e["net"] = logit(np.where(e["target"] == 1, e["neural"], 1 - e["neural"]))
    wanted, prices, close = set(e["event_ticker"]), {}, {}
    for tour in e["tour"].unique():
        for line in kalshi._lines(tour):
            d = json.loads(line)
            if d["event"] in wanted:
                p = sorted(d["prices"], key=lambda c: -c[0])
                last = price_at(p, CLOSE)
                if last and two_sided(last):
                    prices[d["event"]], close[d["event"]] = p, (last[1] + last[2]) / 200
    e["close"] = e["event_ticker"].map(close)
    e["month"] = e["start"].dt.year * 12 + e["start"].dt.month
    return e.dropna(subset=["close"]).sort_values("start").reset_index(drop=True), prices


def entries(events, prices, hold=0, delay=1):
    """Añade el precio de apertura (`open`) y lo que cuesta cada lado `delay` minutos después. Quita los que no tienen."""
    rows = {}
    for r in events.itertuples():
        p = prices[r.event_ticker]
        m = opening(p, r.free, hold)
        if m is None:
            continue
        seen, paid = price_at(p, m), price_at(p, m - delay)
        if two_sided(paid):
            rows[r.Index] = (m, (seen[1] + seen[2]) / 200, paid[2] / 100, 1 - paid[1] / 100)
    return events.join(pd.DataFrame.from_dict(rows, orient="index", columns=["minute", "open", "cost_a", "cost_b"]), how="inner")


def expected_close(d, net=None):
    """Cierre estimado (probabilidad de A) con la apertura y la red. Cada mes se ajusta solo con los anteriores."""
    x = np.column_stack([logit(d["open"]), d["net"] if net is None else net])
    y, month, out = logit(d["close"].to_numpy()), d["month"].to_numpy(), np.full(len(d), np.nan)
    for t in np.unique(month):
        past = month < t
        if past.sum() >= MIN_TRAIN:
            out[month == t] = x[month == t] @ np.linalg.lstsq(x[past], y[past], rcond=None)[0]
    return sigmoid(out)


def bets(d, p, value=True):
    """Una fila por apuesta de 1 unidad. p: cierre estimado (probabilidad de A). Con value=False apuesta a los dos lados."""
    rows = []
    for a in (True, False):
        price = d["cost_a"] if a else d["cost_b"]
        cost = price + fee(price)
        side, close = (p, d["close"]) if a else (1 - p, 1 - d["close"])
        ok = price.between(*PRICE_RANGE) & ~np.isnan(p) & ((side > cost) | (not value))
        rows.append(d.assign(cost=cost, clv=close / cost - 1, roi=(d["target"] == int(a)) / cost - 1)[ok])
    return pd.concat(rows)


def slope(d, p):
    """Puntos que se mueve el precio por cada punto previsto, con IC 95 % por torneos."""
    ok = ~np.isnan(p)
    x, y = (p - d["open"])[ok].to_numpy(), (d["close"] - d["open"])[ok].to_numpy()
    b = (x * y).sum() / (x * x).sum()
    score = pd.Series((y - b * x) * x).groupby(d["tourney_id"][ok].to_numpy()).sum()
    return b, 1.96 * np.sqrt((score ** 2).sum()) / (x * x).sum()


def report(say):
    events, prices = load()
    d = entries(events, prices)
    p = expected_close(d)
    win = d["target"] == 1

    def loss(q):
        return -np.log(np.clip(np.where(win, q, 1 - q), 1e-6, 1))

    def line(name, b):
        if len(b) < 30:
            say(f"   {name:46s} {len(b):6,d}   (muy pocas)")
            return
        (c, ch), (r, rh) = paired(b["clv"], b["tourney_id"]), paired(b["roi"], b["tourney_id"])
        say(f"   {name:46s} {len(b):6,d}   {c:+7.1%} ± {ch:5.1%}   {b['clv'].median():+7.1%}   {r:+7.1%} ± {rh:5.1%}")

    say("PRECIO DE APERTURA Y CLV EN KALSHI | solo simulación | reserva final cerrada")
    say(f"{len(d):,} partidos con apertura, cierre y red, del {d['start'].min():%d-%m-%Y} al {d['start'].max():%d-%m-%Y}. "
        + " ".join(f"{t}: {len(g):,}, apertura {g['minute'].median() / 60:.0f} h antes (mediana)." for t, g in d.groupby("tour")))
    say("\n1) ¿ES PEOR EL PRECIO DE APERTURA? Log-loss, mismos partidos")
    say("   apertura {:.4f} | cierre {:.4f} | el cierre mejora {:.4f} ± {:.4f}".format(
        loss(d["open"]).mean(), loss(d["close"]).mean(), *paired(loss(d["open"]) - loss(d["close"]), d["tourney_id"])))
    ok = ~np.isnan(p)
    say("\n2) ¿ANTICIPA LA RED EL MOVIMIENTO?")
    say("   Por cada punto previsto, el precio se mueve {:.2f} ± {:.2f} puntos".format(*slope(d, p)))
    say("   apertura + red mejora a la apertura en {:.4f} ± {:.4f}".format(
        *paired((loss(d["open"]) - loss(p))[ok], d["tourney_id"][ok])))
    say("\n3) ¿SE GANA ENTRANDO PRONTO? Con diferencial y comisión, IC 95 % por torneos")
    say(f"   {'':46s} {'apuestas':>6s}   {'CLV medio':>15s}   {'mediana':>7s}   {'ROI':>15s}")
    b = bets(d, p)
    line("apertura + red (la prueba de K-05)", b)
    line("sin las 10 apuestas con mejor CLV", b.sort_values("clv").iloc[:-10])
    for minutes in (5, 15, 30):
        e = entries(events, prices, delay=minutes)
        line(f"pagando el precio de {minutes} minutos después", bets(e, expected_close(e)))
    for minutes in (30, 60, 120):
        e = entries(events, prices, hold=minutes)
        line(f"tras {minutes} minutos de precio estable", bets(e, expected_close(e)))
    line("con la red barajada", bets(d, expected_close(d, np.random.default_rng(0).permutation(d["net"]))))
    line("todos los lados, sin modelo", bets(d, p, value=False))
    say("\nOJO: algunas aperturas son precios erróneos que duran unos minutos y en los que casi nadie negocia. Por eso el CLV"
        "\nbaja al esperar. Cuánto se habría podido comprar de verdad no se sabe con estos datos.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true", help=f"reentrenar la red año a año y guardar {PREDICTIONS}")
    if ap.parse_args().train:
        with ProcessPoolExecutor(WORKERS, initializer=_init_worker) as pool:
            pd.concat(pool.map(_run_year, range(YEARS[0], YEARS[1] + 1)), ignore_index=True).to_csv(TABLES / PREDICTIONS, index=False)
    lines = []

    def say(t):
        print(t, flush=True)
        lines.append(t)

    report(say)
    with open(REPORTS / "clv_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
