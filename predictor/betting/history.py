"""
Historial de pronósticos: lo que dijo la red antes de cada partido y qué pasó después, con aciertos y fallos (tarea P-03). No apuesta.

  python -m predictor.betting.history              # guarda los próximos partidos (gasta 1 consulta) y busca los resultados
  python -m predictor.betting.history --offline    # solo busca resultados en lo ya descargado
  python -m predictor.betting.history --export     # además, la copia que se podría publicar: sin cuotas y comprobable

Los pronósticos van en el registro de paper.py, al que solo se puede añadir. De cada partido cuenta el primero que se guardó, y solo si
fue antes de la hora de inicio. Salen todos: los que no tienen resultado se cuentan aparte, no se esconden.

A otra persona solo le demuestra algo si las huellas (paper/bets.seal.csv) se subieron a GitHub antes de jugarse los partidos.

Salida : filas nuevas en paper/bets.db | paper/historial_publico.json, con --export (no se sube solo)
"""
import argparse
import json
from contextlib import closing

import numpy as np
import pandas as pd

from predictor.betting.paper import Ledger, utc_now
from predictor.betting.paper_report import find_event, find_ours, naive
from predictor.common import newest
from predictor.markets import kalshi, upcoming
from predictor.markets.compare_odds import remove_margin

START = pd.Timestamp("2027-01-01")       # los partidos anteriores son de la reserva final: no se miran
LOST = pd.Timedelta(days=7)              # a partir de aquí, un partido sin resultado se cuenta como no encontrado
TWICE = pd.Timedelta(days=3)             # los mismos jugadores en menos tiempo son el mismo partido, aunque cambie su código
COLUMNS = ["fixture", "A", "B", "start", "net", "wta", "tournament", "saved", "row"]
PLAYED, RETIRED, UNPLAYED, WAITING, MISSING = "jugado", "retirada", "no se jugó", "pendiente", "sin resultado"


def forecasts(ledger):
    """El primer pronóstico de cada partido, si se guardó antes de empezar. Las horas, en UTC sin zona."""
    d = ledger.read("forecasts")
    rows = [g | {"saved": naive(r.time), "row": r.row} for r in d.itertuples() for g in r.games] if len(d) else []
    d = pd.DataFrame(rows, columns=COLUMNS)
    d["start"] = d["start"].map(naive).astype("datetime64[ns]")
    d = d[(d["saved"] < d["start"]) & (d["start"] >= START)].drop_duplicates("fixture")
    pair = [" | ".join(sorted(x)) for x in zip(d["A"], d["B"])]
    d = d.assign(pair=pair).sort_values(["start", "row"], kind="stable")
    d = d[~(d.groupby("pair")["start"].diff() < TWICE)].drop(columns="pair")
    if d["tournament"].isna().any():                        # las primeras filas no llevaban el torneo
        names = {g["id"]: g["tournament"] for f in sorted(upcoming.DIR.glob("*.json"))
                 for g in json.loads(f.read_text(encoding="utf-8"))["games"]}
        d["tournament"] = d["tournament"].fillna(d["fixture"].map(names))
    return d.reset_index(drop=True)


def saved_results(ledger):
    d = ledger.read("results")
    return {g["fixture"]: g for games in d["games"] for g in games} if len(d) else {}


def settle(ledger, now=None):
    """Busca en lo ya descargado quién ganó cada partido y lo apunta. Devuelve cuántos."""
    now = now or utc_now()
    d, done = forecasts(ledger), saved_results(ledger)
    d = d[(d["start"] < naive(now)) & ~d["fixture"].isin(done)].reset_index(drop=True)
    if d.empty:
        return 0
    out = {}
    for wta, g in d[d["tournament"].notna()].groupby("wta"):
        out |= {d.at[i, "fixture"]: r for i, r in find_ours(g, newest(wta=bool(wta))).items()}
    rest = d[~d["fixture"].isin(out)]
    if len(rest) and (kalshi.DIR / "markets.csv.gz").exists():          # trae también las previas de Challenger
        events = kalshi.load_events(kalshi.PRICED, open_reserve=True, unplayed=True)
        for r in rest.itertuples():
            if hit := find_event({"pick": r.A, "rival": r.B, "start": r.start.tz_localize("UTC")}, events):
                target = events.at[hit[0], "target"]
                won = None if np.isnan(target) else bool(target) == hit[1]
                out[r.fixture] = {"first": won, "how": UNPLAYED if won is None else PLAYED}
    if out:
        ledger.append("results", {"games": [{"fixture": f, "winner": {True: "A", False: "B", None: None}[r["first"]], "how": r["how"]}
                                            for f, r in out.items()]}, now)
    return len(out)


def table(ledger, now=None):
    """Una fila por pronóstico: a quién daba favorito, con qué probabilidad y qué pasó. `hit` está vacío si no se jugó o no se sabe."""
    now = naive(now or utc_now())
    d, done = forecasts(ledger), saved_results(ledger)
    first = d["net"] >= .5
    d["favourite"], d["confidence"] = d["A"].where(first, d["B"]), np.maximum(d["net"], 1 - d["net"]).astype(float)
    d["winner"] = [{"A": a, "B": b}.get(done.get(f, {}).get("winner")) for f, a, b in zip(d["fixture"], d["A"], d["B"])]
    d["how"] = [done[f]["how"] if f in done else MISSING if s < now - LOST else WAITING for f, s in zip(d["fixture"], d["start"])]
    d["hit"] = (d["winner"] == d["favourite"]).astype(float).where(d["winner"].notna())
    old, new = ledger.read("forecasts"), ledger.read("prices")
    prices = {g["fixture"]: g["prices"] for x in (old, new) if len(x) for games in x["games"] for g in games if "prices" in g}
    pair = [prices.get(f, {}).get(upcoming.REFERENCE, [np.nan, np.nan])[:2] for f in d["fixture"]]
    d["market"] = [float(remove_margin([a], [b])[0]) if a > 1 and b > 1 else np.nan for a, b in pair]
    return d


def summary(d):
    """Cuántos hay de cada clase, acierto, acierto que la propia red esperaba, y la casa en los mismos partidos."""
    k = d[d["hit"].notna()]
    both = k[k["market"].notna() & (k["market"] != .5)]
    house = (both["market"] > .5) == (both["winner"] == both["A"])
    return {"saved": len(d), "played": len(k), "hits": int(k["hit"].sum()), "rate": k["hit"].mean(), "expected": k["confidence"].mean(),
            "waiting": int((d["how"] == WAITING).sum()), "missing": int((d["how"] == MISSING).sum()),
            "unplayed": int((d["how"] == UNPLAYED).sum()),
            "both": len(both), "both_net": both["hit"].mean(), "both_house": house.mean() if len(both) else np.nan}


def collect(ledger, client, models, surfaces, now=None):
    """Guarda el pronóstico de los próximos partidos que aún no lo tenían. Gasta una consulta. Devuelve cuántos."""
    from predictor.betting.overpay import predictions, save
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None)
    tours = [t for t in upcoming.TOURS if models.get(True) or t not in upcoming.WOMEN]
    games = upcoming.next_games(client, tours, now)
    d, _ = predictions(games, models[False], surfaces(games), now, models.get(True))
    return save(ledger, d, now.isoformat(), models) if len(d) else 0


def public(ledger):
    """
    Las filas de pronósticos y resultados como se podrían publicar. Con `previous` cualquiera puede volver a calcular la huella
    (paper.digest) y compararla con las de bets.seal.csv. Las filas antiguas llevaban cuotas, que no se pueden redistribuir: van sin
    ellas y sin comprobar.
    """
    with closing(ledger._open()) as con:
        rows = ledger._rows(con)
    out, previous = [], ""
    for i, time, kind, data, mark in rows:
        if kind in ("forecasts", "results"):
            x, row = json.loads(data), {"row": i, "time": time, "kind": kind, "sha256": mark}
            if any("prices" in g for g in x["games"]):
                x["games"] = [{k: v for k, v in g.items() if k != "prices"} for g in x["games"]]
                out.append(row | {"checkable": False, "data": json.dumps(x, ensure_ascii=False)})
            else:
                out.append(row | {"checkable": True, "data": data, "previous": previous})
        previous = mark
    return out


def load_models():
    """{¿femenino?: predictor} con los datos al día, y una función que da la superficie de cada torneo."""
    from predictor.betting.overpay import surface_of
    from predictor.common import MODELS_DIR
    from predictor.model.predict import Predictor
    today = str(pd.Timestamp.today().date())
    models = {False: Predictor(date=today, folder=newest())}
    if newest(wta=True) and (MODELS_DIR / "neural_wta.pt").exists():
        models[True] = Predictor(date=today, folder=newest(wta=True), wta=True)
    cols = ["tourney_name", "tourney_level", "tourney_date", "surface"]
    matches = {w: pd.read_csv(newest(w) / "atp_matches_clean.csv", usecols=cols, low_memory=False, parse_dates=["tourney_date"])
               for w in models if newest(w)}

    def surfaces(games):
        return {g["tournament"]: surface_of(g["tournament"], g["tour"], matches[g["tour"] in upcoming.WOMEN])
                for g in games if (g["tour"] in upcoming.WOMEN) in matches}

    return models, surfaces


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="no descargar nada ni guardar partidos nuevos")
    ap.add_argument("--export", action="store_true", help="escribir la copia que se podría publicar")
    args = ap.parse_args()
    ledger = Ledger()
    if not args.offline:
        from predictor.markets.oddspapi import Client, read_key
        print(f"Pronósticos guardados ahora: {collect(ledger, Client(read_key()), *load_models())}")
    print(f"Resultados nuevos: {settle(ledger)}")
    s, problems = summary(table(ledger)), ledger.verify()
    print(f"{s['saved']} pronósticos: {s['played']} con resultado, {s['waiting']} pendientes, {s['unplayed']} que no se jugaron y "
          f"{s['missing']} sin resultado encontrado")
    if s["played"]:
        print(f"Aciertos: {s['hits']} de {s['played']} ({s['rate']:.1%}); la red esperaba acertar el {s['expected']:.1%}")
    print("Registro intacto" if not problems else "REGISTRO ALTERADO: " + "; ".join(problems))
    if args.export:
        path = ledger.path.with_name("historial_publico.json")
        path.write_text(json.dumps(public(ledger), ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Copia sin cuotas en {path}. No se ha publicado")


if __name__ == "__main__":
    main()
