"""
Cuotas de los próximos partidos ATP, Challenger y WTA, casa por casa, de OddsPapi. Las usa la pantalla «Cuotas» de la web.

El plan gratuito da 250 consultas al mes y cada puesta al día gasta 1 por la lista de partidos y 1 por casa y grupo de 5
torneos, así que solo se pide cuando alguien pulsa el botón y todo queda guardado en odds/live/, que no se sube.

OddsPapi se deja a ratos casas sin contestar, sin decir por qué (visto el 29-12-2026: 18 partidos con cuota y, 16 segundos
después, 1). Por eso se recuerda el último precio de cada casa durante MEMORY horas, con la hora en que se vio.
Este archivo no puede apostar: solo lee precios.
"""
import json

import pandas as pd

from predictor.common import ROOT
from predictor.markets.oddspapi import SIDES, TENNIS, WINNER, flip

DIR = ROOT / "odds" / "live"
REFERENCE = "pinnacle"             # sirve para calcular el precio justo; no tiene licencia en España
SPANISH = {"bet365.es": "bet365", "bwin.es": "bwin", "leovegas.es": "LeoVegas", "winamax.es": "Winamax", "betway.es": "Betway",
           "codere.es": "Codere"}
DEFAULT = ("bet365.es", "bwin.es", "leovegas.es")      # las que más se parecen a las casas con las que se probó la regla
NAMES = SPANISH | {REFERENCE: "Pinnacle"}
TOURS = ("ATP", "Challenger", "WTA", "WTA 125")
WOMEN = TOURS[2:]
CATEGORIES = {"WTA 125K": "WTA 125"}       # cómo los llama OddsPapi, si no es igual
MIXED = "United Cup"                # hombres y mujeres en el mismo torneo
DAYS = 7                           # hasta cuándo se miran partidos (la web admite menos de 10)
GROUP = 5                          # torneos por consulta, como mucho
MEMORY = 3                         # horas que se recuerda un precio que ahora no contestan


def tidy(raw, tours, now):
    """
    Individuales que todavía no han empezado y ya tienen cuotas. La United Cup cuenta como ATP aunque trae también partidos
    femeninos: overpay.board los distingue por los nombres.
    """
    rows = []
    for x in raw or []:
        names, name = [x.get("participant1Name"), x.get("participant2Name")], x["tournamentName"]
        mixed = x["categoryName"] == MIXED
        tour = "ATP" if mixed else CATEGORIES.get(x["categoryName"], x["categoryName"])
        singles = "Women Singles" if tour in WOMEN else "Men Singles"
        if (tour in tours and (mixed or name.endswith(singles)) and x["statusId"] == 0 and x.get("hasOdds") is not False
                and all(names) and not any("/" in n for n in names)):
            rows.append({"id": x["fixtureId"], "tour": tour, "tournament": name.removesuffix(f" {singles}").rstrip(","),
                         "tournament_id": x["tournamentId"], "player_A": flip(names[0]), "player_B": flip(names[1]),
                         "start": pd.Timestamp(x["startTime"]).tz_localize(None).isoformat()})
    return sorted((r for r in rows if pd.Timestamp(r["start"]) > now), key=lambda r: (r["start"], r["id"]))


def groups(games):
    """Los torneos con partidos, de GROUP en GROUP; primero los más importantes."""
    ids = list(dict.fromkeys(g["tournament_id"] for g in sorted(games, key=lambda g: TOURS.index(g["tour"]))))
    return [ids[a:a + GROUP] for a in range(0, len(ids), GROUP)]


def cost(houses, n_groups):
    return 1 + houses * n_groups


def fixtures_in(answer):
    """Los partidos de la respuesta, que puede ser una lista o un solo partido."""
    if isinstance(answer, list):
        for x in answer:
            yield from fixtures_in(x)
    elif isinstance(answer, dict):
        if "fixtureId" in answer:
            yield answer
        else:
            for x in answer.values():
                yield from fixtures_in(x)


def winner_price(fixture, house):
    """[cuota del jugador 1, cuota del 2, hora del último cambio], o None si la casa no acepta apuestas al ganador."""
    h = (fixture.get("bookmakerOdds") or {}).get(house) or {}
    market = (h.get("markets") or {}).get(WINNER) or {}
    if h.get("suspended") or h.get("bookmakerIsActive") is False or market.get("marketActive") is False:
        return None
    sides = [((market.get("outcomes") or {}).get(s) or {}).get("players", {}).get("0") or {} for s in SIDES[WINNER]]
    if any(s.get("active") is False or not (s.get("price") or 0) > 1 for s in sides):
        return None
    return [sides[0]["price"], sides[1]["price"], max(str(s.get("changedAt") or "") for s in sides)]


def quota(client):
    """(gastadas, tope) del mes. Preguntarlo no gasta."""
    q = client.get("account")["subscriptions"][0]
    return q["request_count"], q["request_limit"]


def next_games(client, tours=TOURS, now=None):
    """Los individuales de los próximos DAYS días que ya tienen cuotas. Gasta una consulta."""
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None)
    return tidy(client.get("fixtures", sportId=TENNIS, statusId=0, **{
        "from": f"{now:%Y-%m-%dT%H:%M:%SZ}", "to": f"{now + pd.Timedelta(days=DAYS):%Y-%m-%dT%H:%M:%SZ}"}), tours, now)


def download(client, houses, tours=TOURS, now=None, say=lambda text: None):
    """Pide los partidos y las cuotas de cada casa, y lo guarda. RuntimeError si no queda cupo o la web no responde."""
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None)
    used, limit = quota(client)
    if limit - used < 1:
        raise RuntimeError(f"No quedan consultas este mes ({used} de {limit}). El cupo vuelve el día 1")
    say("Buscando los próximos partidos…")
    games = next_games(client, tours, now)
    parts, houses = groups(games), [*houses, REFERENCE]
    if limit - used < cost(len(houses), len(parts)):
        raise RuntimeError(f"Hacen falta {cost(len(houses), len(parts))} consultas y quedan {limit - used}. Elige menos casas o circuitos")
    before, prices, problems, wanted = latest(), {}, [], {g["id"] for g in games}
    for house in houses:
        say(f"Cuotas de {NAMES[house]}…")
        try:
            for part in parts:
                for x in fixtures_in(client.get("odds-by-tournaments", tournamentIds=",".join(map(str, part)), bookmaker=house)):
                    if x["fixtureId"] in wanted and (p := winner_price(x, house)):
                        prices.setdefault(x["fixtureId"], {})[house] = [*p, now.isoformat()]
        except RuntimeError as e:
            problems.append(f"{NAMES[house]}: {e}")
    oldest = (now - pd.Timedelta(hours=MEMORY)).isoformat()
    for i, seen in (before or {"prices": {}})["prices"].items():
        for house, p in seen.items():
            if i in wanted and house in houses and p[3] >= oldest:
                prices.setdefault(i, {}).setdefault(house, p)
    used, limit = quota(client)
    out = {"time": now.isoformat(), "houses": houses, "tours": list(tours), "games": games, "prices": prices, "problems": problems,
           "used": used, "limit": limit}
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / f"{now:%Y-%m-%d_%H%M%S}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def fresh(snapshot, fixture, house):
    """Si el precio se ha visto en esta misma descarga, y no en una anterior."""
    p = snapshot["prices"].get(fixture, {}).get(house)
    return bool(p) and p[3] == snapshot["time"]


def latest():
    """Lo último que se descargó, o None."""
    files = sorted(DIR.glob("*.json"))
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None
