"""
¿Qué casa paga de más en los próximos partidos? La regla A de first_hours.py (tareas R-05 y R-09) con las cuotas de upcoming.py.
En los partidos femeninos es la misma regla con los mismos pesos, y con la red afinada para ellos (S-02).

El precio justo sale de mezclar la media de las demás casas (al menos dos, contando Pinnacle) con la red. Se avisa si una casa
paga más de un 10 % por encima, ese precio se acaba de ver y faltan 3 horas o más. Solo avisa: aquí no se apuesta.
"""
import re

import numpy as np
import pandas as pd

from predictor.betting.first_hours import EARLY, RULES, values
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


def board(snapshot, pr, surfaces, rule="A", now=None, women=None):
    """
    Una fila por partido con cuotas: lo que dice la red, las cuotas de cada casa y la apuesta que más paga de más. `surfaces` da
    la superficie de cada torneo, y `women` es el predictor de los partidos femeninos; sin él, no salen. Devuelve también los
    partidos en los que no se reconoce a algún jugador.
    """
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None)
    people, unknown, rows = {False: People(pr)} | ({True: People(women)} if women else {}), [], []
    for g in snapshot["games"]:
        if g["id"] in snapshot["prices"] and pd.Timestamp(g["start"]) > now:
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
