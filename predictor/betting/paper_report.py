"""
Cierra solo las apuestas en papel y escribe el informe por semanas: CLV, resultado y cuánto falta para la puerta 3.

  python -m predictor.betting.paper_report              # busca cierres y resultados nuevos y escribe el informe
  python -m predictor.betting.paper_report --offline    # con lo que ya está descargado

El CLV compara el precio apuntado con el de cierre sin margen: cuota × probabilidad de cierre − 1. El cierre es el punto
medio de Kalshi 5 minutos antes de empezar, aunque la apuesta se apuntara en otra casa: es un precio público y sin margen.
Si el partido no está en Kalshi y lo apuntó overpay.py, el cierre es el de Pinnacle sin su margen (OddsPapi; no gasta consultas) y el
resultado sale de nuestros datos al día (live.py).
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
from predictor.common import newest
from predictor.markets import kalshi
from predictor.markets.compare_odds import remove_margin
from predictor.markets.oddspapi import SIDES, WINNER, Client, compact, read_key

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
    events = kalshi.load_events(kalshi.PRICED, open_reserve=True, unplayed=True)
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
    rest = waiting[~waiting["row"].isin(found)]
    return len(found) + (settle_elsewhere(ledger, rest[rest["fixture"].notna()], offline, now) if "fixture" in rest else 0)


def pinnacle_close(client, bet):
    """Probabilidad de quien se eligió al cerrar Pinnacle, sin su margen, o None. La consulta no gasta cupo."""
    try:
        got = compact(client.get("historical-odds", fixtureId=bet["fixture"], bookmakers="pinnacle"), naive(bet["start"]))
    except RuntimeError:
        return None
    sides = got.get("pinnacle", {}).get(WINNER, {})
    last = [[q for q in sides.get(s, []) if q[0] >= CLOSE and q[2]][-1:] for s in SIDES[WINNER]]
    if not all(last):
        return None
    p = float(remove_margin([last[0][0][1]], [last[1][0][1]])[0])
    return p if bet["first"] else 1 - p


def find_ours(games, folder):
    """
    {índice: quién ganó (`first`: el jugador A, el B o None si no se jugó) y cómo} de los partidos que ya están en nuestros datos al día.
    games: columnas A, B, start (UTC) y tournament. El torneo tiene que coincidir, para no coger otro partido reciente de los mismos.
    """
    if folder is None:
        return {}
    out, start = {}, games["start"].map(lambda t: naive(t) if pd.Timestamp(t).tzinfo else pd.Timestamp(t))
    m = pd.read_csv(folder / "atp_matches_clean.csv", low_memory=False, parse_dates=["tourney_date"])
    m = m[m["tourney_date"] >= start.min() - pd.Timedelta(days=21)].reset_index(drop=True)
    words = [set(kalshi.tokens(t)) for t in m["tourney_name"]]
    for i, r in games.iterrows():
        here = m[[bool(kalshi.place(r["tournament"]) & w) for w in words]].reset_index(drop=True)
        e = pd.DataFrame([{"player_A": r["A"], "player_B": r["B"], "start": start[i], "round": "", "qualifying": False}])
        k = kalshi.match_events(e, here).iloc[0] if len(here) else -1
        if k >= 0:
            like = [kalshi.same_player(kalshi.tokens(r[p]), kalshi.tokens(here.at[k, "winner_name"])) for p in "AB"]
            void = "W/O" in str(here.at[k, "score"])
            out[i] = {"first": None if void else like[0] > like[1],
                      "how": "no se jugó" if void else "retirada" if here.at[k, "is_retirement"] else "jugado"}
    return out


def our_results(bets):
    """{fila de la apuesta: lo que paga por unidad} de los partidos que ya están en nuestros datos al día."""
    out = {}
    for wta, g in bets.groupby("wta"):
        found = find_ours(g.rename(columns={"pick": "A", "rival": "B"}), newest(wta=bool(wta)))
        out |= {g.at[i, "row"]: 1.0 if r["first"] is None else g.at[i, "odds"] * r["first"] for i, r in found.items()}
    return out


def settle_elsewhere(ledger, bets, offline, now):
    """Cierra las que apuntó overpay.py y no están en Kalshi. Devuelve cuántas."""
    if bets.empty:
        return 0
    paid, games = our_results(bets), {g["fixture"]: g for row in ledger.read("forecasts")["games"] for g in row}
    client = None if offline or not paid else Client(read_key())
    for bet in bets[bets["row"].isin(paid)].to_dict("records"):
        bet["first"] = games[bet["fixture"]]["A"] == bet["pick"]
        close = pinnacle_close(client, bet) if client else None
        ledger.append("settle", {
            "bet": int(bet["row"]), "close": None if close is None else round(close, 4), "paid": float(paid[bet["row"]]),
            "start": bet["start"], "late": False, "group": bet["tournament"], "source": "Pinnacle y live.py"}, now)
    return len(paid)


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
