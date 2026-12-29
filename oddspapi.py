"""
Cuotas con hora de bwin España, Pinnacle y Codere, de OddsPapi (tareas V-02 y V-05 del README).

  python oddspapi.py            # descarga lo que falte (se puede cortar y seguir después)
  python oddspapi.py --check    # cuánto hay descargado y cuántas consultas quedan este mes

Hace falta una clave gratuita, en un archivo .env que no se sube a GitHub:  ODDSPAPI_KEY=...
El plan gratuito da 250 consultas al mes. Pedir la lista de partidos gasta una por cada 9 días; el histórico de precios no
gasta, pero hay que esperar 3 segundos entre consultas. Este script no puede apostar.

Tres cosas que hay que saber:
  - Solo se piden partidos anteriores a la reserva final, y solo se guardan precios anteriores al inicio.
  - La hora de cada precio es la de OddsPapi: puede tardar en ver un cambio de la casa.
  - Sus condiciones prohíben redistribuir los datos: se quedan en odds/, que no se sube.

Salida en odds/oddspapi/: fixtures_<día>.json y prices.jsonl.gz
"""
import argparse
import gzip
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from common import RESERVE_START, ROOT
from kalshi import match_events

API = "https://api.oddspapi.io/v4/"
DIR = ROOT / "odds" / "oddspapi"
PRICES = DIR / "prices.jsonl.gz"
TENNIS = 12
FIRST_DATE = "2026-01-03"          # no hay histórico anterior a 2026
DAYS = 9                           # días por consulta de partidos (la web admite menos de 10)
HOUSES = ("bwin.es", "pinnacle", "codere.es")      # tres como mucho por consulta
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


def tidy_fixtures(raw):
    """Individuales masculinos ya terminados, ATP y Challenger, anteriores a la reserva final."""
    rows = [{"id": x["fixtureId"], "tour": x["categoryName"], "tournament": x["tournamentName"], "player_A": flip(x["participant1Name"]),
             "player_B": flip(x["participant2Name"]), "start": pd.Timestamp(x.get("trueStartTime") or x["startTime"]).tz_localize(None),
             "real_start": bool(x.get("trueStartTime")), "round": "", "qualifying": False}
            for x in raw if x["categoryName"] in ("ATP", "Challenger") and "Men Singles" in x["tournamentName"] and x["statusId"] == 2]
    d = pd.DataFrame(rows).drop_duplicates("id")
    return d[d["start"] < pd.Timestamp(RESERVE_START)].sort_values(["start", "id"]).reset_index(drop=True)


def load_fixtures(client=None):
    """Partidos de todos los tramos. Con `client`, pide los que falten (una consulta del cupo cada uno)."""
    raw = []
    for a, b in windows():
        path = DIR / f"fixtures_{a:%Y-%m-%d}.json"
        if not path.exists():
            if client is None:
                raise SystemExit("Faltan partidos: ejecuta python oddspapi.py")
            got = client.get("fixtures", sportId=TENNIS, statusId=2, **{"from": f"{a:%Y-%m-%dT%H:%M:%SZ}", "to": f"{b:%Y-%m-%dT%H:%M:%SZ}"})
            DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(got or [], ensure_ascii=False), encoding="utf-8")
        raw += json.loads(path.read_text(encoding="utf-8"))
    return tidy_fixtures(raw)


def link(fixtures, matches):
    """Añade `row`, la posición de cada partido en `matches`, y deja solo los del cuadro principal que se han encontrado."""
    d = fixtures.assign(row=match_events(fixtures, matches).to_numpy())
    d = d[d["row"] >= 0]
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


def load_prices(path=PRICES):
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {r["id"]: r["houses"] for r in map(json.loads, f)}


def our_matches():
    m = pd.read_csv("atp_matches_clean.csv", low_memory=False)
    m = m[(m["tourney_date"] >= "2025-12-20") & (m["tourney_date"] < RESERVE_START) & (m["level_source"] != "futures")]
    return m.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="solo cuenta lo que hay")
    ap.add_argument("--limit", type=int, help="partidos que se piden como mucho")
    args = ap.parse_args()
    client = Client(read_key())
    fixtures = link(load_fixtures(None if args.check else client), our_matches())
    done = load_prices()
    todo = fixtures[~fixtures["id"].isin(done)]
    quota = client.get("account")["subscriptions"][0]
    print(f"{len(fixtures):,} partidos del cuadro principal; {len(done):,} con el histórico ya pedido; faltan {len(todo):,}. "
          f"Cupo del mes: {quota['request_count']} de {quota['request_limit']}", flush=True)
    if args.check:
        for house in HOUSES:
            print(f"   {house:10s} {sum(house in v for v in done.values()):,}")
        return
    # Orden al azar: si se corta, lo descargado sigue siendo una muestra de todas las fechas
    rows = list(todo.itertuples())
    random.Random(0).shuffle(rows)
    began, failed = time.monotonic(), 0
    for n, r in enumerate(rows[:args.limit], 1):
        try:
            got = client.get("historical-odds", fixtureId=r.id, bookmakers=",".join(HOUSES))
        except RuntimeError as e:
            failed += 1
            print(f"   {e}", flush=True)
            if failed >= 5:
                raise SystemExit("Demasiados fallos: se para aquí. Lo descargado está guardado; vuelve a ejecutarlo más tarde") from None
            continue
        failed = 0
        line = json.dumps({"id": r.id, "houses": compact(got, r.start)}, separators=(",", ":")) + "\n"
        with open(PRICES, "ab") as f:              # cada partido va entero en un solo bloque: un corte no estropea el archivo
            f.write(gzip.compress(line.encode("utf-8")))
        if n % 100 == 0 or n == len(rows):
            pace = (time.monotonic() - began) / n
            print(f"   {n:,} de {len(rows):,}; quedan {pace * (len(rows) - n) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
