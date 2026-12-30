"""
¿Qué casa paga de más en los próximos partidos? La regla A de first_hours.py (tareas R-05 y R-09) con las cuotas de upcoming.py.
En los partidos femeninos es la misma regla con los mismos pesos, y con la red afinada para ellos (S-02).

El precio justo sale de mezclar la media de las demás casas (al menos dos, contando Pinnacle) con la red. Se avisa si una casa
paga más de un 10 % por encima, ese precio se acaba de ver y faltan 3 horas o más. Solo avisa: aquí no se apuesta.

  python -m predictor.betting.overpay            # pide las cuotas (gasta consultas), enseña los avisos y los apunta en papel

Cada aviso se apunta solo en el registro de papel (paper.py), una vez por partido, y también lo que dice la red de cada partido la
primera vez que se ve (S-03). La web hace lo mismo al pulsar «Actualizar cuotas». paper_report.py busca después qué pasó.
"""
import argparse
import re

import numpy as np
import pandas as pd

from predictor.betting.first_hours import EARLY, RULES, values
from predictor.betting.paper import Ledger, model_version
from predictor.betting.staking import next_stake
from predictor.markets.kalshi import same_player, tokens
from predictor.markets.upcoming import MIXED, REFERENCE, WOMEN, fresh

WEIGHTS = {"A": (0.4615, 0.5399)}  # cuota y red: lo que da first_hours.weights(), con partidos hasta 2025
SLAMS = {"Australian Open": "Hard", "French Open": "Clay", "Wimbledon": "Grass", "US Open": "Hard"}

NO_ALERTS = "WTA 125"          # a sus jugadoras les faltan partidos de junio a septiembre de 2026 (wta_live.py): solo se enseñan


class People:
    """Busca a un jugador de OddsPapi entre los que han jugado en los dos últimos años."""

    def __init__(self, pr, days=730):
        last = pr.elo["last_day"]
        self.names, self.size, self.where = {}, {}, {}
        for p in pr.elo["gen_r"]:
            if pr.day - last.get(p, -10**9) <= days and (words := tokens(pr.name(p))):
                self.names[p], self.size[p] = words, pr.elo["gen_n"].get(p, 0)
                for w in words:
                    self.where.setdefault(w, set()).add(p)

    def find(self, name):
        """El id del jugador, o None si no se reconoce con seguridad."""
        words = tokens(name)
        near = {p for w in words for p in self.where.get(w, ())}
        score = {p: same_player(words, self.names[p]) for p in near}
        sure = [p for p, s in score.items() if s > .99]
        if not sure:                   # «Aleksandr» por «Alexander»: mismo apellido y misma inicial, y que no haya otro
            sure = [p for p, s in score.items() if s >= .5 and self.names[p][0][0] == words[0][0]]
            return sure[0] if len(sure) == 1 else None
        return max(sure, key=self.size.get)


def surface_of(tournament, tour, matches):
    """La superficie de la última edición del torneo en `matches`, o None. En los Grand Slam ya se sabe."""
    if tournament in SLAMS:
        return SLAMS[tournament]
    city = re.sub(r"\b(ATP|WTA|Challenger|[IVX]+|\d+K?)\b", " ", tournament.split(",")[0])
    words = set(tokens(city))
    level = matches["tourney_level"].astype(str)
    m = matches[level == "C"] if tour in ("Challenger", "WTA 125") else matches[(level != "C") & ~level.str.match(r"\d")]     # sin ITF
    m = m.drop_duplicates(["tourney_name", "tourney_date"]).sort_values("tourney_date", ascending=False)
    for name, surface in zip(m["tourney_name"], m["surface"]):
        if words and words <= set(tokens(name)):
            return surface
    return None


def predictions(games, pr, surfaces, now, women=None):
    """
    Lo que dice la red de los partidos que no han empezado, una fila por partido. `surfaces` da la superficie de cada torneo, y `women`
    es el predictor de los partidos femeninos; sin él, no salen. Devuelve también los partidos en los que no se reconoce a algún jugador.
    """
    people, unknown, rows = {False: People(pr)} | ({True: People(women)} if women else {}), [], []
    for g in games:
        if pd.Timestamp(g["start"]) > now:
            mixed = g["tournament"] == MIXED
            for wta in (False, True) if mixed else (g["tour"] in WOMEN,):
                a, b = (people[wta].find(g[f"player_{s}"]) if wta in people else None for s in "AB")
                if a is not None and b is not None and a != b:
                    rows.append(g | {"a": a, "b": b, "surface": surfaces.get(g["tournament"]) or "Hard", "wta": wta,
                                     "best_of": 5 if g["tournament"] in SLAMS and not wta else 3})
                    break
            else:
                if not mixed and (g["tour"] in WOMEN) in people:
                    unknown.append(f"{g['player_A']} – {g['player_B']}")
    d = pd.DataFrame(rows)
    if d.empty:
        return d, unknown
    d["start"] = pd.to_datetime(d["start"])
    d["hours"] = (d["start"] - now).dt.total_seconds() / 3600
    d["net"] = np.nan
    for (surface, best_of, tour, wta), g in d.groupby(["surface", "best_of", "tour", "wta"]):
        d.loc[g.index, "net"] = (women if wta else pr).pairs_proba(list(zip(g["a"], g["b"])), surface, best_of,
                                                                   is_main=int(tour in ("ATP", "WTA")))
    return d, unknown


def board(snapshot, pr, surfaces, rule="A", now=None, women=None):
    """`predictions` de los partidos con cuotas, con las de cada casa y la apuesta que más paga de más."""
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None)
    d, unknown = predictions([g for g in snapshot["games"] if g["id"] in snapshot["prices"]], pr, surfaces, now, women)
    if d.empty:
        return d, unknown
    can_bet = [h for h in snapshot["houses"] if h != REFERENCE]
    nothing = [np.nan, np.nan]
    x = np.array([[snapshot["prices"][i].get(h, nothing)[:2] for h in (*can_bet, REFERENCE)] for i in d["id"]], dtype=float)
    v = np.nan_to_num(values(x, d["net"].to_numpy(), rule, WEIGHTS[rule], len(can_bet)), nan=-1).reshape(len(d), -1)
    best, row = v.argmax(axis=1), np.arange(len(d))
    d["value"] = np.where(v[row, best] > -1, v[row, best], np.nan)
    known = d["value"].notna()
    d["house"] = pd.Series([can_bet[k // 2] for k in best], index=d.index).where(known)
    d["pick"] = d["player_A"].where(best % 2 == 0, d["player_B"]).where(known)
    d["odds"] = pd.Series(x[row, best // 2, best % 2], index=d.index).where(known)
    d["fair"] = d["odds"] / (1 + d["value"])
    d["fresh"] = [fresh(snapshot, i, h) for i, h in zip(d["id"], d["house"])]
    d["alert"] = (d["value"] > RULES[rule]) & (d["hours"] >= EARLY / 60) & d["fresh"] & (d["tour"] != NO_ALERTS)
    return d, unknown


def save(ledger, d, seen, models, prices=None):
    """
    Guarda en el registro el pronóstico de los partidos de `d` que no lo tenían, y devuelve cuántos. La primera cuota que se ve de cada
    uno va en otra fila: no se puede redistribuir, y así las de los pronósticos se podrán publicar enteras y comprobar.
    """
    rows = {kind: ledger.read(kind) for kind in ("forecasts", "prices")}
    games = [g for x in rows.values() if len(x) for games in x["games"] for g in games]
    known, priced = {g["fixture"] for g in games if "net" in g}, {g["fixture"] for g in games if "prices" in g}
    new = d[~d["id"].isin(known)]
    if len(new):
        ledger.append("forecasts", {
            "seen": seen, "models": {str(bool(w)): model_version(models[w]) for w in new["wta"].unique()},
            "games": [{"fixture": r.id, "A": r.player_A, "B": r.player_B, "start": r.start.tz_localize("UTC").isoformat(timespec="minutes"),
                       "net": round(r.net, 4), "wta": bool(r.wta), "tournament": r.tournament, "surface": r.surface,
                       "best_of": int(r.best_of)} for r in new.itertuples()]})
    found = [{"fixture": i, "prices": {h: p[:2] for h, p in prices[i].items()}} for i in d["id"] if i not in priced and prices.get(i)
             ] if prices else []
    if found:
        ledger.append("prices", {"seen": seen, "games": found})
    return len(new)


def record(ledger, d, snapshot, models):
    """
    Apunta en papel los avisos de `d` y el pronóstico de los partidos que no tenían, y devuelve cuántos avisos. `models` es
    {¿femenino?: predictor}. En las apuestas, `p` es la probabilidad del precio justo, y `net`, la de la red.
    """
    if d.empty:
        return 0
    bets = ledger.read("bet")
    known = set(bets["fixture"].dropna()) if "fixture" in bets else set()
    start = {r.id: r.start.tz_localize("UTC").isoformat(timespec="minutes") for r in d.itertuples()}
    versions = {bool(wta): model_version(models[wta]) for wta in d["wta"].unique()}
    save(ledger, d, snapshot["time"], models, snapshot["prices"])
    n = 0
    for r in d[d["alert"] & ~d["id"].isin(known)].sort_values("start").itertuples():
        stake = next_stake(ledger, 1 / r.fair, r.odds, r.start.tz_localize("UTC"))
        if stake:
            first = r.pick == r.player_A
            ledger.append("bet", {
                "pick": r.pick, "rival": r.player_B if first else r.player_A, "start": start[r.id], "where": r.house,
                "odds": float(r.odds), "p": round(1 / r.fair, 4), "net": round(r.net if first else 1 - r.net, 4), "stake": stake,
                "surface": r.surface, "best_of": int(r.best_of), "main": r.tour in ("ATP", "WTA"), "wta": bool(r.wta), "fixture": r.id,
                "tournament": r.tournament, "seen": snapshot["time"], "model": versions[bool(r.wta)]})
            n += 1
    return n


def main():
    from predictor.common import MODELS_DIR, newest
    from predictor.markets import upcoming
    from predictor.markets.oddspapi import Client, read_key
    from predictor.model.predict import Predictor
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--houses", nargs="+", default=list(upcoming.DEFAULT), choices=list(upcoming.SPANISH))
    ap.add_argument("--tours", nargs="+", default=list(upcoming.TOURS[:3]), choices=list(upcoming.TOURS))
    args = ap.parse_args()
    today = str(pd.Timestamp.today().date())
    models = {False: Predictor(date=today, folder=newest())}
    if newest(wta=True) and (MODELS_DIR / "neural_wta.pt").exists():
        models[True] = Predictor(date=today, folder=newest(wta=True), wta=True)
    last = upcoming.download(Client(read_key()), args.houses, args.tours, say=print)
    cols = ["tourney_name", "tourney_level", "tourney_date", "surface"]
    matches = {wta: pd.read_csv(newest(wta) / "atp_matches_clean.csv", usecols=cols, low_memory=False) for wta in models if newest(wta)}
    surfaces = {g["tournament"]: surface_of(g["tournament"], g["tour"], matches[g["tour"] in WOMEN])
                for g in last["games"] if (g["tour"] in WOMEN) in matches}
    d, unknown = board(last, models[False], surfaces, women=models.get(True))
    n = record(Ledger(), d, last, models)
    print(f"{len(d)} partidos con cuotas, {len(unknown)} sin reconocer. Avisos apuntados ahora: {n}. "
          f"Consultas del mes: {last['used']} de {last['limit']}")
    if len(d):
        alerts = d.loc[d["alert"], ["start", "pick", "house", "odds", "fair", "value"]]
        print("Ningún aviso" if alerts.empty else alerts.to_string(index=False))


if __name__ == "__main__":
    main()
