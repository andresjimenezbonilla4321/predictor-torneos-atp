"""
Cierra solo las apuestas en papel y escribe el informe por semanas: CLV, resultado y cuánto falta para la puerta 3.

  python -m predictor.betting.paper_report              # busca cierres y resultados nuevos y escribe el informe
  python -m predictor.betting.paper_report --offline    # con lo que ya está descargado

El CLV compara el precio apuntado con el de cierre sin margen: cuota × probabilidad de cierre − 1. El cierre es el punto
medio de Kalshi 5 minutos antes de empezar, aunque la apuesta se apuntara en otra casa: es un precio público y sin margen.
Solo se consultan los partidos apuntados en el registro; el resto de la reserva final no se mira.

run_pipeline.py --live lo ejecuta al terminar si hay apuestas apuntadas.

Salida : filas nuevas en paper/bets.db | paper/weekly_report.txt
"""
import argparse
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from predictor.betting.clv import CLOSE, price_at, two_sided
from predictor.betting.paper import DB, Ledger, utc_now
from predictor.betting.simulator import GATE_BETS, ratio
from predictor.betting.staking import BANK, capital
from predictor.markets import kalshi

MAX_DELAY = pd.Timedelta(days=3)          # un partido puede retrasarse por lluvia
MAX_EARLY = pd.Timedelta(hours=12)
MIN_GROUPS = 10                           # torneos necesarios para dar un intervalo de confianza


def naive(time):
    """Hora UTC sin zona, como las de Kalshi."""
    return pd.Timestamp(time).tz_convert("UTC").tz_localize(None)


def find_event(bet, events):
    """(posición en `events`, ¿la apuesta es por A?) del partido de una apuesta, o None."""
    pick, rival = kalshi.tokens(bet["pick"]), kalshi.tokens(bet["rival"])
    gap = events["start"] - naive(bet["start"])
    near, best = gap.between(-MAX_EARLY, MAX_DELAY), (0, None)
    for r, g in zip(events[near].itertuples(), gap[near]):
        a, b = kalshi.tokens(r.player_A), kalshi.tokens(r.player_B)
        for side_a, (x, y) in ((True, (a, b)), (False, (b, a))):
            s = min(kalshi.same_player(pick, x), kalshi.same_player(rival, y))
            if s:
                best = max(best, (s - 0.01 * abs(g) / pd.Timedelta(days=1), (r.Index, side_a)), key=lambda x: x[0])
    return best[1]


def closing(event_tickers):
    """Punto medio de A justo antes del inicio (dict por partido). Falta si no había compra y venta."""
    out = {}
    for tour in kalshi.PRICED:
        for line in kalshi._lines(tour):
            if line[10:line.index('"', 10)] in event_tickers:
                d = json.loads(line)
                last = price_at(sorted(d["prices"], key=lambda c: -c[0]), CLOSE)
                if last and two_sided(last):
                    out[d["event"]] = (last[1] + last[2]) / 200
    return out


def settle(ledger, offline=False, now=None):
    """Cierra las apuestas de partidos ya resueltos. Devuelve cuántas ha cerrado."""
    now = now or utc_now()
    bets, done = ledger.read("bet"), ledger.read("settle")
    if bets.empty:
        return 0
    waiting = bets[~bets["row"].isin(done["bet"] if len(done) else [])]
    waiting = waiting[waiting["start"].map(naive) <= naive(now)]
    if waiting.empty:
        return 0
    if not offline:
        api, markets, matches = kalshi.update_events()
    events = kalshi.load_events(open_reserve=True, unplayed=True)
    found = {bet["row"]: hit for bet in waiting.to_dict("records") if (hit := find_event(bet, events))}
    tickers = {events.at[i, "event_ticker"] for i, _ in found.values()}
    if not offline and tickers:
        todo = kalshi.pending_prices(markets, matches)
        cutoff = pd.Timestamp(api.get("/historical/cutoff")["market_settled_ts"])
        kalshi.download_prices(api, todo[todo["event_ticker"].isin(tickers)], cutoff)
    close = closing(tickers)

    for bet in waiting.to_dict("records"):
        if bet["row"] not in found:
            continue
        i, side_a = found[bet["row"]]
        e = events.loc[i]
        p = close.get(e["event_ticker"])
        payout = e["payout"] if side_a else 1 - e["payout"]
        if np.isnan(e["target"]) and "kalshi" not in bet["where"].lower():
            paid = 1.0                                       # partido no jugado: una casa devuelve la apuesta
        else:
            paid = float(payout * bet["odds"])               # en Kalshi, un contrato no jugado se paga a un precio intermedio
        ledger.append("settle", {
            "bet": int(bet["row"]), "close": None if p is None else round(p if side_a else 1 - p, 4), "paid": paid,
            "start": f"{e['start'].isoformat()}+00:00", "late": bool(naive(bet["time"]) >= e["start"]),
            "group": str(e["tournament"]), "source": e["event_ticker"]}, now)
    return len(found)


def results(ledger):
    """Una fila por apuesta cerrada, con su CLV y su beneficio por unidad. Las apuntadas con el partido empezado no cuentan."""
    bets, done = ledger.read("bet"), ledger.read("settle")
    if bets.empty or done.empty:
        return pd.DataFrame()
    end = done.set_index("bet")[["close", "paid", "start", "late", "group"]]
    d = bets.merge(end, left_on="row", right_index=True, suffixes=("", "_real"))
    d = d[~d["late"].astype(bool)].copy()
    d["clv"] = d["odds"] * d["close"].astype(float) - 1
    d["profit"] = d["paid"] - 1
    d["week"] = d["start_real"].map(naive).dt.to_period("W-SUN").dt.start_time
    return d


def _line(name, d):
    def cell(values, mask):
        if not mask.any():
            return f"{'-':>16s}"
        mean, half = ratio((values * d["stake"])[mask], d["stake"][mask], d["group"][mask])
        return f"{mean:+7.1%} ± {half:5.1%}" if d["group"][mask].nunique() >= MIN_GROUPS else f"{mean:+7.1%}        "
    known = d["clv"].notna()
    good = f"{(d['clv'][known] > 0).mean():.0%}" if known.any() else "-"
    return (f"   {name:22s} {len(d):8,d} {d['stake'].sum():10,.1f} {cell(d['clv'], known)} {good:>9s} "
            f"{cell(d['profit'], d['paid'].notna())} {(d['profit'] * d['stake']).sum():+10,.2f}")


def report(ledger, say, now=None):
    now = now or utc_now()
    problems, bets, d = ledger.verify(), ledger.read("bet"), results(ledger)
    say(f"APUESTAS EN PAPEL | informe semanal del {now:%d-%m-%Y} | sin dinero real")
    say("Registro intacto" if not problems else "REGISTRO ALTERADO, ESTAS CIFRAS NO VALEN: " + "; ".join(problems))
    done = ledger.read("settle")
    closed, old = len(done), 0
    if len(bets):
        waiting = ~bets["row"].isin(done["bet"] if closed else [])
        old = int((waiting & (bets["start"].map(naive) < naive(now - timedelta(days=4)))).sum())
    say(f"Apuntadas: {len(bets):,} | cerradas: {closed:,} | anuladas por apuntarse con el partido empezado: {closed - len(d):,}")
    if old:
        say(f"OJO: {old} apuestas de hace más de 4 días siguen sin cierre. Se cierran a mano con: python -m predictor.betting.paper settle")
    if closed:
        say(f"Capital ficticio: {BANK} unidades al empezar, {capital(ledger):.2f} ahora")
    if d.empty:
        say("\nTodavía no hay apuestas cerradas.")
        return
    say("\nPor unidad apostada; IC 95 % por torneos (con pocos torneos no se da)")
    say(f"   {'semana del':22s} {'apuestas':>8s} {'apostado':>10s} {'CLV':>16s} {'CLV > 0':>9s} {'ROI':>16s} {'ganancia':>10s}")
    for week, g in d.groupby("week"):
        say(_line(f"{week:%d-%m-%Y}", g))
    say(_line("TOTAL", d))
    if d["where"].nunique() > 1:
        say("\nPor sitio")
        for where, g in d.groupby("where"):
            say(_line(where[:22], g))
    k = d[d["clv"].notna()]
    if k.empty:
        return
    say(f"\nProbabilidad media: la red {k['p'].mean():.1%}, el cierre {k['close'].astype(float).mean():.1%}, "
        f"el precio pagado {(1 / k['odds']).mean():.1%}")
    mean, half = ratio(k["clv"] * k["stake"], k["stake"], k["group"])
    ok = len(d) >= GATE_BETS and mean > half and (d["profit"] * d["stake"]).sum() >= 0
    say(f"Confirmación en vivo: {len(d):,} de {GATE_BETS:,} apuestas. "
        f"{'Cumple' if ok else 'Todavía no cumple'} las condiciones de la puerta 3")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DB, help="otro registro, por ejemplo para practicar")
    ap.add_argument("--offline", action="store_true", help="no descargar nada")
    args = ap.parse_args()
    ledger, lines = Ledger(args.file), []

    def say(t):
        print(t, flush=True)
        lines.append(t)

    n = settle(ledger, args.offline)
    if n:
        print(f"Apuestas cerradas ahora: {n}")
    report(ledger, say)
    ledger.path.with_name("weekly_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
