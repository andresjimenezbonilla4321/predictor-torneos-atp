"""
Cuotas con hora de Pinnacle, de cinco casas con licencia en España y de la bet365 internacional, de OddsPapi (tareas V-02, V-05,
V-07, R-12 y S-29 de docs/registro.md).

  python -m predictor.markets.oddspapi            # descarga lo que falte (se puede cortar y seguir después)
  python -m predictor.markets.oddspapi --check    # cuánto hay descargado y cuántas consultas quedan este mes
  python -m predictor.markets.oddspapi --wta      # lo mismo con el tenis femenino, sin la bet365 internacional (S-29)

Hace falta una clave gratuita, en un archivo .env que no se sube a GitHub:  ODDSPAPI_KEY=...
El plan gratuito da 250 consultas al mes. Pedir la lista de partidos gasta una por cada 9 días; el histórico de precios no
gasta, pero hay que esperar 3 segundos entre consultas. Este script no puede apostar.

Tres cosas que hay que saber:
  - Solo se piden partidos anteriores a la reserva final, y solo se guardan precios anteriores al inicio.
  - La hora de cada precio es la de OddsPapi: puede tardar en ver un cambio de la casa.
  - Sus condiciones prohíben redistribuir los datos: se quedan en odds/, que no se sube.

Salida en odds/oddspapi/: fixtures_<día>.json, prices.jsonl.gz y prices_wta.jsonl.gz
"""
import argparse
import gzip
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from predictor.common import RESERVE_START, ROOT, TABLES, WTA_SERVE
from predictor.markets.kalshi import match_events, place, tokens

API = "https://api.oddspapi.io/v4/"
DIR = ROOT / "odds" / "oddspapi"
PRICES, PRICES_WTA = DIR / "prices.jsonl.gz", DIR / "prices_wta.jsonl.gz"
TOURS = {False: (("ATP", "Challenger"), "Men Singles"), True: (("WTA", "WTA 125K"), "Women Singles")}      # ¿femenino?
TENNIS = 12
FIRST_DATE = "2026-01-03"          # no hay histórico anterior a 2026
DAYS = 9                           # días por consulta de partidos (la web admite menos de 10)
HOUSES = ("bwin.es", "pinnacle", "betway.es", "leovegas.es", "winamax.es", "codere.es")      # por orden de importancia
FIRST_ASKED = ("bwin.es", "pinnacle", "codere.es")      # lo que se pidió en las líneas que no lo dicen
ABROAD, ABROAD_FROM = "bet365", "2026-03-10"      # la internacional, solo para medir (R-12); antes no hay histórico
PER_QUERY = 3                      # casas por consulta, como mucho
WINNER, FIRST_SET = "121", "123"   # identificadores de mercado; en los dos, primero el jugador 1 y después el 2
SIDES = {WINNER: ("121", "122"), FIRST_SET: ("123", "124")}
GAP = {"historical-odds": 3.1}     # segundos entre consultas
KEY_NAME = "ODDSPAPI_KEY"


def read_key(path=ROOT / ".env"):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == KEY_NAME and value.strip():
                return value.strip()
    raise SystemExit(f"Falta la clave: crea un archivo .env con la línea {KEY_NAME}=tu_clave")


class Client:
    """Consultas de una en una, con la espera que pide la web. La clave no aparece nunca en los mensajes de error."""

    def __init__(self, key):
        self.key, self.last = key, {}

    def get(self, path, tries=6, **query):
        """La respuesta, o None si no hay datos (404)."""
        url = API + path + "?" + urllib.parse.urlencode(query | {"apiKey": self.key})
        why = ""
        for k in range(tries):
            time.sleep(max(self.last.get(path, 0) + GAP.get(path, 0.8) - time.monotonic(), 0))
            self.last[path] = time.monotonic()
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python"}), timeout=60) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                why = f"error {e.code}"
                if e.code != 429 and e.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                why = type(e).__name__
            time.sleep(min(2 ** k, 30))
        raise RuntimeError(f"OddsPapi no responde a {path}: {why}") from None


def windows(first=FIRST_DATE, end=RESERVE_START, days=DAYS):
    """Tramos de fechas que cubren desde `first` hasta el día anterior a `end`, que nunca pasa de la reserva final."""
    end = min(pd.Timestamp(end), pd.Timestamp(RESERVE_START))
    a = pd.Timestamp(first)
    while a < end:
        b = min(a + pd.Timedelta(days=days), end)
        yield a, b
        a = b


def flip(name):
    """'Prizmic, Dino' -> 'Dino Prizmic'"""
    return " ".join(reversed(str(name).split(", ", 1)))


def tidy_fixtures(raw, wta=False, until=RESERVE_START):
    """Individuales ya terminados de ATP y Challenger, o de WTA y WTA 125, anteriores a `until` (la reserva final)."""
    tours, kind = TOURS[wta]
    rows = [{"id": x["fixtureId"], "tour": x["categoryName"], "tournament": x["tournamentName"], "player_A": flip(x["participant1Name"]),
             "player_B": flip(x["participant2Name"]), "start": pd.Timestamp(x.get("trueStartTime") or x["startTime"]).tz_localize(None),
             "real_start": bool(x.get("trueStartTime")), "round": "", "qualifying": False}
            for x in raw if x["categoryName"] in tours and kind in x["tournamentName"] and x["statusId"] == 2]
    d = pd.DataFrame(rows).drop_duplicates("id")
    return d[d["start"] < pd.Timestamp(until)].sort_values(["start", "id"]).reset_index(drop=True)


def load_fixtures(client=None, wta=False):
    """Partidos de todos los tramos. Con `client`, pide los que falten (una consulta del cupo cada uno)."""
    raw = []
    for a, b in windows():
        path = DIR / f"fixtures_{a:%Y-%m-%d}.json"
        if not path.exists():
            if client is None:
                raise SystemExit("Faltan partidos: ejecuta python -m predictor.markets.oddspapi")
            got = client.get("fixtures", sportId=TENNIS, statusId=2, **{"from": f"{a:%Y-%m-%dT%H:%M:%SZ}", "to": f"{b:%Y-%m-%dT%H:%M:%SZ}"})
            DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(got or [], ensure_ascii=False), encoding="utf-8")
        raw += json.loads(path.read_text(encoding="utf-8"))
    return tidy_fixtures(raw, wta)


def link(fixtures, matches):
    """
    Añade `row`, la posición de cada partido en `matches`, y deja solo los del cuadro principal que se han encontrado. Si dos jugadores
    se cruzan dos semanas seguidas, el nombre del torneo evita confundir la previa de una con el cuadro de la otra.
    """
    d = fixtures.assign(row=match_events(fixtures, matches).to_numpy())
    d = d[d["row"] >= 0]
    words = {t: set(tokens(t)) for t in matches["tourney_name"].unique()}
    day = pd.to_datetime(matches.groupby("tourney_name")["tourney_date"].max())
    linked = matches["tourney_name"].to_numpy()[d["row"]]
    wrong = [not (p := place(t)) & words[got] and any(p & w and abs((s - day[n]).days) <= 16 for n, w in words.items())
             for t, s, got in zip(d["tournament"], d["start"], linked)]
    d = d[~np.array(wrong, dtype=bool)]
    d = d[matches["is_qualifying"].to_numpy()[d["row"]] == 0]
    return d.drop_duplicates("row", keep="last").reset_index(drop=True)


def compact(answer, start):
    """{casa: {mercado: {resultado: [[minutos antes del inicio, cuota, 1 si estaba abierta], ...]}}}, del más antiguo al más reciente."""
    out = {}
    for house, h in (answer or {}).get("bookmakers", {}).items():
        for market, m in h.get("markets", {}).items():
            for side, o in m.get("outcomes", {}).items():
                prices = []
                for e in o.get("players", {}).get("0", []):
                    before = (start - pd.Timestamp(e["createdAt"]).tz_localize(None)).total_seconds() / 60
                    if before > 0 and e.get("price"):
                        prices.append([round(before, 2), e["price"], int(e.get("active") is not False)])
                if prices:
                    out.setdefault(house, {}).setdefault(market, {})[side] = sorted(prices, key=lambda q: -q[0])
    return out


def read_lines(path=PRICES):
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_prices(path=PRICES):
    """{partido: {casa: precios}}, juntando todas las consultas de cada partido."""
    out = {}
    for r in read_lines(path):
        out.setdefault(r["id"], {}).update(r["houses"])
    return out


def pending(ids, lines, wanted=HOUSES):
    """Consultas que faltan, como (partido, casas). Primero las de las casas más importantes, y dentro de cada grupo al azar."""
    asked = {}
    for r in lines:
        asked.setdefault(r["id"], set()).update(r.get("asked", FIRST_ASKED))
    out = []
    for i in ids:
        left = [h for h in wanted if h not in asked.get(i, ())]
        out += [(wanted.index(left[a]), i, left[a:a + PER_QUERY]) for a in range(0, len(left), PER_QUERY)]
    random.Random(0).shuffle(out)      # si se corta, lo descargado sigue siendo una muestra de todas las fechas
    return [(i, houses) for _, i, houses in sorted(out, key=lambda q: q[0])]


def our_matches(wta=False):
    m = pd.read_csv((WTA_SERVE.parent if wta else TABLES) / "atp_matches_clean.csv", low_memory=False)
    m = m[(m["tourney_date"] >= "2025-12-20") & (m["tourney_date"] < RESERVE_START) & (m["level_source"] != "futures")]
    return m.reset_index(drop=True)


def fetch(client, todo, start, path):
    """Pide los precios con hora de cada (partido, casas) de `todo` y los añade a `path`. start: hora de inicio de cada partido."""
    began, failed, main_left = time.monotonic(), 0, sum(HOUSES[0] in houses for _, houses in todo)
    for n, (i, houses) in enumerate(todo, 1):
        try:
            got = client.get("historical-odds", fixtureId=i, bookmakers=",".join(houses))
        except RuntimeError as e:
            failed += 1
            print(f"   {e}", flush=True)
            if failed >= 5:
                raise SystemExit("Demasiados fallos: se para aquí. Lo descargado está guardado; vuelve a ejecutarlo más tarde") from None
            continue
        failed = 0
        line = json.dumps({"id": i, "asked": houses, "houses": compact(got, start[i])}, separators=(",", ":")) + "\n"
        with open(path, "ab") as f:              # cada consulta va entera en un solo bloque: un corte no estropea el archivo
            f.write(gzip.compress(line.encode("utf-8")))
        if n % 100 == 0 or n in (main_left, len(todo)):
            pace = (time.monotonic() - began) / n
            hours = [pace * max(last - n, 0) / 3600 for last in (len(todo), main_left)]
            print(f"   {n:,} de {len(todo):,}; quedan {hours[0]:.1f} h, y {hours[1]:.1f} h para completar {HOUSES[0]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="solo cuenta lo que hay")
    ap.add_argument("--limit", type=int, help="consultas que se hacen como mucho")
    ap.add_argument("--wta", action="store_true", help="el tenis femenino")
    args = ap.parse_args()
    client, path = Client(read_key()), PRICES_WTA if args.wta else PRICES
    fixtures = link(load_fixtures(None if args.check else client, args.wta), our_matches(args.wta))
    start = fixtures.set_index("id")["start"]
    lines = read_lines(path)
    todo = pending(start.index, lines)
    if not args.wta:
        todo += pending(start.index[start >= ABROAD_FROM], lines, (ABROAD,))
    main_left = sum(HOUSES[0] in houses for _, houses in todo)
    quota = client.get("account")["subscriptions"][0]
    print(f"{len(start):,} partidos del cuadro principal. Faltan {len(todo):,} consultas; "
          f"las {main_left:,} primeras son las de {HOUSES[0]}. "
          f"Cupo del mes: {quota['request_count']} de {quota['request_limit']}", flush=True)
    if args.check:
        done = load_prices(path)
        for house in (*HOUSES, ABROAD):
            print(f"   {house:10s} {sum(house in v for v in done.values()):,}")
        return
    fetch(client, todo[:args.limit], start, path)


if __name__ == "__main__":
    main()
