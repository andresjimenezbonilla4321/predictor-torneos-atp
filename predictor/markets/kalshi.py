"""
Precios históricos de Kalshi, un mercado de predicción con compra y venta fechadas al minuto.

  python -m predictor.markets.kalshi              # descarga o pone al día partidos y precios (se puede cortar y seguir después)
  python -m predictor.markets.kalshi --check      # cuántos partidos se encuentran en nuestros datos y cuántos tienen precio previo

Son datos públicos: no hace falta cuenta ni clave, y este script no puede apostar.

Tres cosas que hay que saber:
  - Cada partido tiene dos mercados ("gana X", "gana Y"). Con uno basta: comprar "no" de X es apostar por Y, así que el
    precio de compra (ask) sirve para apostar por X y 1 - precio de venta (bid) para apostar por Y.
  - La hora prevista del mercado (occurrence_datetime) NO es la del inicio: la mitad de los partidos ya han terminado a
    esa hora. El inicio está en la ficha del partido (milestones), y es el que se usa aquí.
  - Solo se descargan precios anteriores al inicio.

Salida en data/raw/kalshi/ (no se sube a GitHub): markets.csv.gz, matches.csv.gz y prices_<circuito>.jsonl
"""
import argparse
import gzip
import hashlib
import json
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from predictor.common import RESERVE_START, ROOT, TABLES, close_reserve

API = "https://api.elections.kalshi.com/trade-api/v2"
DIR = ROOT / "data" / "raw" / "kalshi"
SERIES = {"atp": "KXATPMATCH", "challenger": "KXATPCHALLENGERMATCH", "wta": "KXWTAMATCH", "itf": "KXITFMATCH"}
PRICED = ("atp", "challenger", "wta")      # de los Futures (itf) solo interesa quién ganó
FIRST_ITF = "2026-05-01"
FIRST_DATE = "2025-05-01"
NEW_PLAYER = 10 ** 13        # identificadores de jugadores que solo aparecen en Kalshi
MAX_CANDLES = 4990          # minutos que admite una consulta (unos 3 días y medio)
RATE = 5                    # consultas por segundo al empezar; se ajusta a lo que admite el servidor

ROUNDS = {"Final": "F", "Semifinal": "SF", "Quarterfinal": "QF", "Round Of 16": "R16", "Round Of 32": "R32", "Round Of 64": "R64",
          "Round Of 128": "R128"}
MARKET_COLS = ["ticker", "event_ticker", "yes_sub_title", "open_time", "close_time", "result", "settlement_value_dollars",
               "volume_fp"]


# ------------------------------- consultas -------------------------------
class Client:
    """Consultas a la API con un ritmo común a todos los hilos: baja si el servidor pide calma y sube poco a poco si no."""

    def __init__(self, rate=RATE):
        self.gap, self.next, self.lock, self.waits = 1 / rate, 0.0, threading.Lock(), 0

    def _turn(self):
        with self.lock:
            now = time.monotonic()
            self.next = max(self.next + self.gap, now)
            return self.next - now

    def _pace(self, ok):
        with self.lock:
            self.gap = max(self.gap * 0.998, 0.05) if ok else min(self.gap * 1.05, 1.0)
            self.waits += not ok

    def get(self, path, tries=9):
        for k in range(tries):
            time.sleep(max(self._turn(), 0))
            req = urllib.request.Request(API + path, headers={"User-Agent": "python", "Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = r.read()
                    self._pace(True)
                    return json.loads(gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code != 429 and e.code < 500:
                    raise
                self._pace(False)
                time.sleep(max(float(e.headers.get("Retry-After") or 0), min(0.5 * 2 ** k, 20)))
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(min(2 ** k, 20))
        raise RuntimeError(f"Kalshi no responde: {path}")

    def pages(self, path, key):
        cursor = ""
        while True:
            d = self.get(path + (f"&cursor={cursor}" if cursor else ""))
            yield d[key]
            cursor = d.get("cursor")
            if not cursor or not d[key]:
                return


# ------------------------------- descarga -------------------------------
def _read(name):
    path = DIR / name
    return pd.read_csv(path, low_memory=False) if path.exists() else None


def download_markets(api):
    """Mercados ya resueltos. Vienen del más reciente al más antiguo: se para al llegar a los que ya están."""
    old = _read("markets.csv.gz")
    known = set(old["ticker"]) if old is not None else set()

    def one(path):
        rows = []
        for page in api.pages(path, "markets"):
            rows += [{c: m.get(c) for c in MARKET_COLS} for m in page]
            if page and all(m["ticker"] in known for m in page):
                break
        return rows

    paths = [p for s in SERIES.values() for p in (f"/historical/markets?series_ticker={s}&limit=1000",
                                                  f"/markets?series_ticker={s}&status=settled&limit=1000")]
    with ThreadPoolExecutor(len(paths)) as pool:
        new = pd.DataFrame([r for rows in pool.map(one, paths) for r in rows], columns=MARKET_COLS)
    out = pd.concat([old, new], ignore_index=True).drop_duplicates("ticker", keep="last").sort_values("ticker")
    out.to_csv(DIR / "markets.csv.gz", index=False)
    return out


def download_matches(api):
    """Ficha de cada partido: hora de inicio, ronda y torneo."""
    old = _read("matches.csv.gz")
    since = FIRST_DATE if old is None else str(pd.Timestamp(old["start"].max()[:10]) - pd.Timedelta(days=15))[:10]
    if old is not None and not old["event_ticker"].str.startswith(SERIES["itf"]).any():
        since = FIRST_ITF
    wanted, rows = tuple(f"{s}-" for s in SERIES.values()), []
    for page in api.pages(f"/milestones?limit=500&type=tennis_tournament_singles&minimum_start_date={since}T00:00:00Z", "milestones"):
        for m in page:
            for event in {*(m.get("primary_event_tickers") or []), *(m.get("related_event_tickers") or [])}:
                if event.startswith(wanted):
                    d = m["details"]
                    rows.append({"event_ticker": event, "start": m["start_date"], "end": m.get("end_date"), "round": d.get("round"),
                                 "tournament": d.get("tournament_name"), "tour": d.get("tour"), "updated": m.get("last_updated_ts")})
    out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values("updated", kind="stable")
    out = out.drop_duplicates("event_ticker", keep="last").sort_values("event_ticker")
    out.to_csv(DIR / "matches.csv.gz", index=False)
    return out


def compact(candles, start):
    """[minutos antes del inicio, venta (bid), compra (ask), último cruce, volumen], en centavos. Nada posterior al inicio."""
    def cents(side):            # algún minuto viene sin precio en uno de los lados
        v = (side or {}).get("close")
        return None if v is None else round(100 * float(v), 2)
    return [[round((start - c["end_period_ts"]) / 60), *(cents(c.get(k)) for k in ("yes_bid", "yes_ask", "price")),
             round(float(c.get("volume") or 0))] for c in candles if c["end_period_ts"] <= start]


def pending_prices(markets, matches):
    """Un mercado por partido (el primero por orden alfabético), sin los ya descargados. Primero, ATP y Challenger antes de la reserva."""
    m = markets[markets["event_ticker"].str.startswith(tuple(f"{SERIES[t]}-" for t in PRICED))]
    m = m.sort_values("ticker").drop_duplicates("event_ticker").merge(matches[["event_ticker", "start"]], on="event_ticker")
    m["start"], m["open_time"] = pd.to_datetime(m["start"], format="ISO8601"), pd.to_datetime(m["open_time"], format="ISO8601")
    done = {json.loads(line)["event"] for tour in PRICED for line in _lines(tour)}
    m = m[~m["event_ticker"].isin(done) & (m["open_time"] < m["start"])]
    m["reserve"] = m["start"] >= pd.Timestamp(RESERVE_START, tz="UTC")
    m["wta"] = m["event_ticker"].str.startswith(SERIES["wta"])
    return m.sort_values(["reserve", "wta", "start"])


def _lines(tour):
    """Un partido por línea. Se ignora la última si quedó a medias (descarga en marcha o interrumpida)."""
    path = DIR / f"prices_{tour}.jsonl"
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.endswith("]}")] if path.exists() else []


def download_prices(api, todo, cutoff, workers=6, seconds=None):
    """Precios de cada partido desde que abre el mercado hasta que empieza. Escribe cada uno en cuanto llega."""
    tour_of = {s: t for t, s in SERIES.items()}
    files = {t: open(DIR / f"prices_{t}.jsonl", "a", encoding="utf-8", newline="\n") for t in PRICED}
    for f in files.values():
        if f.tell() and Path(f.name).read_bytes()[-1:] != b"\n":
            f.write("\n")
    t0 = time.monotonic()

    def one(r):
        if seconds and time.monotonic() - t0 > seconds:
            return None
        start = int(r.start.timestamp())
        first = max(int(r.open_time.timestamp()), start - MAX_CANDLES * 60)
        query = f"candlesticks?start_ts={first}&end_ts={start}&period_interval=1"
        series = r.ticker.split("-")[0]
        urls = [f"/historical/markets/{r.ticker}/{query}", f"/series/{series}/markets/{r.ticker}/{query}"]
        for url in urls if pd.Timestamp(r.close_time) < cutoff else urls[::-1]:
            d = api.get(url)
            if d is not None:
                return tour_of[series], {"event": r.event_ticker, "ticker": r.ticker, "start": start,
                                         "prices": compact(d.get("candlesticks") or [], start)}
        return None

    n = 0
    try:
        with ThreadPoolExecutor(workers) as pool:
            for job in as_completed([pool.submit(one, r) for r in todo.itertuples()]):
                if job.result():
                    tour, row = job.result()
                    files[tour].write(json.dumps(row, separators=(",", ":")) + "\n")
                    n += 1
                    if n % 500 == 0:
                        files[tour].flush()
                        print(f"  {n:,} de {len(todo):,} partidos | {n / (time.monotonic() - t0):.1f} por segundo", flush=True)
    finally:
        for f in files.values():
            f.close()
    return n


def update_events():
    """Pone al día la lista de partidos y quién ganó, sin precios."""
    DIR.mkdir(parents=True, exist_ok=True)
    api = Client()
    return api, download_markets(api), download_matches(api)


def update(seconds=None, reserve=True):
    api, markets, matches = update_events()
    print(f"Mercados: {len(markets):,} | fichas de partidos: {len(matches):,}", flush=True)
    todo = pending_prices(markets, matches)
    if not reserve:
        todo = todo[~todo["reserve"]]
    print(f"Partidos sin precios todavía: {len(todo):,}", flush=True)
    cutoff = pd.Timestamp(api.get("/historical/cutoff")["market_settled_ts"])
    n = download_prices(api, todo, cutoff, seconds=seconds)
    print(f"Descargados: {n:,} | veces que el servidor pidió esperar: {api.waits}")


# ------------------------------- lectura -------------------------------
def load_events(tours=("atp", "challenger"), open_reserve=False, unplayed=False):
    """
    Un partido por fila: jugadores A (el del mercado descargado) y B, inicio, ronda, torneo y si ganó A. Los que no se
    jugaron se liquidan a un precio intermedio y quedan fuera; con `unplayed` se incluyen, sin ganador (target = NaN), y se
    añade lo que pagó cada contrato por A (`payout`). La reserva final no se devuelve salvo que se pida.
    """
    k = _read("markets.csv.gz").sort_values("ticker")
    a, b = k.drop_duplicates("event_ticker"), k.drop_duplicates("event_ticker", keep="last")
    d = a.merge(b[["event_ticker", "ticker", "yes_sub_title"]], on="event_ticker", suffixes=("", "_b"))
    ok = d["result"].isin(["yes", "no"])
    if unplayed:
        d["payout"] = np.where(ok, d["result"] == "yes", pd.to_numeric(d["settlement_value_dollars"]))
        ok = d["payout"].notna()
    d = d[(d["ticker"] != d["ticker_b"]) & ok]
    d = d.merge(_read("matches.csv.gz").drop(columns=["updated"]), on="event_ticker")
    d["tour"] = d["event_ticker"].str.split("-").str[0].map({s: t for t, s in SERIES.items()})
    d = d[d["tour"].isin(tours)].rename(columns={"yes_sub_title": "player_A", "yes_sub_title_b": "player_B"})
    for c in ("start", "end", "open_time", "close_time"):
        d[c] = pd.to_datetime(d[c], format="ISO8601").dt.tz_localize(None)
    d["target"] = d["payout"].where(d["result"].isin(["yes", "no"])) if unplayed else (d["result"] == "yes").astype(int)
    d["volume"] = pd.to_numeric(d["volume_fp"])
    d["qualifying"] = d["round"].astype(str).str.startswith("Qualif")
    cols = ["event_ticker", "tour", "tournament", "round", "qualifying", "open_time", "start", "end", "player_A", "player_B",
            "target", "volume", *(["payout"] if unplayed else [])]
    return close_reserve(d[cols].sort_values(["start", "event_ticker"]), "start", open_reserve).reset_index(drop=True)


OTHER_NAME = {"French Open": "Roland Garros"}     # torneos que en nuestros datos se llaman de otra forma
COMMON = {"atp", "wta", "challenger", "open", "cup", "international"}       # no distinguen un torneo de otro


def tokens(name):
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().replace("'", "")
    return [t for t in "".join(c if c.isalpha() else " " for c in text).split() if len(t) > 1]


def same_player(a, b):
    """Parecido entre dos nombres (listas de palabras), de 0 a 1. Compartir solo el nombre de pila no cuenta."""
    common = set(a) & set(b)
    share = len(common) / max(min(len(set(a)), len(set(b))), 1)
    if not common or not (a[-1] in common or b[-1] in common) or (a[-1] != b[-1] and share <= 0.5):
        return 0.0
    return share


def place(tournament):
    """Las palabras que distinguen a un torneo: {"brisbane"} en «ATP Brisbane, Australia Men Singles»."""
    name = tournament.split(",")[0].removesuffix(" Men Singles").removesuffix(" Women Singles")
    words = {w for w in tokens(name) if not any(c.isdigit() for c in w)}
    return next((set(tokens(new)) for old, new in OTHER_NAME.items() if set(tokens(old)) <= words), words - COMMON or words)


def match_events(events, matches):
    """
    Posición en `matches` (columnas de atp_matches_clean.csv) del partido de cada fila de `events`, o -1. Tienen que
    coincidir los dos jugadores y las fechas; si quedan varios, deciden la ronda, si es de la previa y la cercanía.
    """
    where = {}
    for col in ("winner_name", "loser_name"):
        for i, name in enumerate(matches[col]):
            for t in tokens(name):
                where.setdefault(t, set()).add(i)
    day = pd.to_datetime(matches["tourney_date"]).to_numpy()
    quali, rounds = matches["is_qualifying"].to_numpy() == 1, matches["round"].to_numpy()
    names = [[tokens(n) for n in matches[c]] for c in ("winner_name", "loser_name")]

    out = []
    for r in events.itertuples():
        a, b = tokens(r.player_A), tokens(r.player_B)
        near = {i for t in a for i in where.get(t, ())} & {i for t in b for i in where.get(t, ())}
        best = (0, -1)
        for i in near:
            gap = (r.start - pd.Timestamp(day[i])).days
            if not -9 <= gap <= 16:
                continue
            w, l = names[0][i], names[1][i]
            s = max(min(same_player(a, w), same_player(b, l)), min(same_player(a, l), same_player(b, w)))
            if s:
                s += 0.1 * (ROUNDS.get(r.round) == rounds[i]) - 0.2 * (quali[i] != r.qualifying) - 0.01 * abs(gap)
                best = max(best, (s, i))
        out.append(best[1])
    return pd.Series(out, index=events.index)


def quotes(events, minutes_before=0):
    """
    Último precio de cada partido al menos `minutes_before` minutos antes de empezar: bid, ask (centavos, sobre el
    jugador A), minutos de antigüedad y volumen negociado hasta entonces. NaN si no había compra o venta.
    """
    rows = {}
    for tour in events["tour"].unique():
        for line in _lines(tour):
            d = json.loads(line)
            past = [c for c in d["prices"] if c[0] >= minutes_before]
            if past:
                last = max(past, key=lambda c: -c[0])
                ok = None not in last[1:3] and 0 < last[1] < last[2] < 100
                rows[d["event"]] = (last[1] if ok else np.nan, last[2] if ok else np.nan, last[0], sum(c[4] for c in past))
    q = pd.DataFrame.from_dict(rows, orient="index", columns=["bid", "ask", "minutes", "traded"])
    return events.join(q, on="event_ticker")


# ------------------------------- previas de Challenger y Futures -------------------------------
INFO = ["id", "name", "hand", "ht", "ioc"]


class People:
    """Busca por nombre a los jugadores de unos partidos (formato de atp_matches.csv) y, si se da, en la lista completa."""

    def __init__(self, matches, players=None):
        p = pd.concat([matches[[f"{s}_{c}" for c in INFO]].set_axis(INFO, axis=1) for s in ("winner", "loser")])
        self.info = p.drop_duplicates("id", keep="last").set_index("id")
        self.names, self.by_token = {}, {}
        for pid, name in self.info["name"].items():
            self.names[pid] = tokens(name)
            for t in self.names[pid]:
                self.by_token.setdefault(t, set()).add(pid)
        self.listed = {}
        if players is not None:
            full = [" ".join(sorted(tokens(f"{a} {b}"))) for a, b in zip(players["name_first"].fillna(""), players["name_last"].fillna(""))]
            unique = ~pd.Series(full).duplicated(keep=False)
            self.listed = {name: pid for name, pid, ok in zip(full, players["player_id"], unique) if ok}

    def find(self, name, draw=()):
        """Identificador del jugador: primero entre los del cuadro y después entre todos."""
        me = tokens(name)
        for group, least in ((draw, 0.4), (None, 0.6)):
            score = {pid: same_player(me, self.names[pid]) for t in me for pid in self.by_token.get(t, ())
                     if group is None or pid in group}
            best = [pid for pid, v in score.items() if v == max(score.values()) and v > least]
            if len(best) == 1:
                return best[0]
        if len(me) > 1 and " ".join(sorted(me)) in self.listed:
            return self.listed[" ".join(sorted(me))]
        # si no está, o hay dos iguales, es alguien nuevo: identificador estable a partir del nombre
        return NEW_PLAYER + int.from_bytes(hashlib.sha256("".join(me).encode()).digest()[:5])

    def sides(self, event, draw=()):
        """Columnas winner_* y loser_* de un partido de Kalshi."""
        row = {}
        a, b = (event.player_A, event.player_B) if event.target else (event.player_B, event.player_A)
        for side, name in (("winner", a), ("loser", b)):
            pid = self.find(name, draw)
            known = pid in self.info.index
            row |= {f"{side}_id": pid, f"{side}_name": self.info.at[pid, "name"] if known else name}
            row |= {f"{side}_{c}": self.info.at[pid, c] if known else np.nan for c in ("hand", "ht", "ioc")}
        return row


def futures_results(futures, matches, players, events):
    """
    Partidos de Futures posteriores a los de `futures` (formato de atp_matches.csv), con marcador neutro (6-4 6-4). El
    torneo empieza el lunes de esa semana y la superficie es la última que se usó en esa sede. Se quitan las previas:
    Kalshi les da el mismo nombre que a las primeras rondas, pero se juegan de sábado a lunes.
    """
    last = pd.Timestamp(str(futures["tourney_date"].max()))
    e = events[~events["qualifying"] & (events["start"] >= last + pd.Timedelta(days=7))]
    e = e.assign(name=e["round"].astype(str).str.title().map(ROUNDS)).dropna(subset=["name", "tournament"])
    place = lambda s: s.map(lambda x: " ".join(tokens(str(x).split(" ", 1)[-1])))              # "M25 Maringá" y "M15 Maringa"
    surface = futures.sort_values("tourney_date").groupby(place(futures["tourney_name"]))["surface"].last().str.title()
    people = People(pd.concat([d[d["tourney_date"] >= d["tourney_date"].max() - 30000] for d in (futures, matches)]), players)
    local = e["start"] - pd.Timedelta(hours=4)                    # lo que empieza de madrugada (hora UTC) es del día anterior
    main = ~(e["name"].isin(["R64", "R32", "R16"]) & local.dt.day_of_week.isin([5, 6, 0]))
    e, local = e[main], local[main]
    monday = local.dt.normalize() - pd.to_timedelta(local.dt.day_of_week, unit="D")
    rows = []
    for r, day, where in zip(e.itertuples(), monday, place(e["tournament"])):
        rows.append({"tourney_id": f"{day:%Y}-ITF-{day:%m%d}-{r.tournament}", "tourney_name": r.tournament, "surface": surface.get(where),
                     "tourney_level": r.tournament[1:3], "tourney_date": int(f"{day:%Y%m%d}"), "best_of": 3, "level_source": "futures",
                     "source_year": day.year, "match_num": 0, "score": "6-4 6-4", "round": r.name, **people.sides(r)})
    return pd.DataFrame(rows, columns=[c for c in futures.columns if not rows or c in rows[0]])


def qualifying_results(matches, events):
    """
    Partidos de las previas de Challenger que faltan en `matches` (formato de atp_matches.csv). Kalshi solo dice quién
    ganó: van con un marcador neutro (6-4 6-4) y sin estadísticas. El torneo es el que empieza más cerca de entre los
    que tienen partidos del cuadro final con ese nombre en Kalshi. Los jugadores se buscan por nombre, primero en el
    cuadro de ese torneo y después entre todos.
    """
    m = matches[matches["tourney_date"] >= int((events["start"].min() - pd.Timedelta(days=20)).strftime("%Y%m%d"))]
    m = m.reset_index(drop=True)
    look = m.assign(tourney_date=pd.to_datetime(m["tourney_date"].astype(str), format="%Y%m%d"),
                    is_qualifying=m["round"].isin(["Q1", "Q2", "Q3"]).astype(int))
    e = events.assign(pos=match_events(events, look))
    main = e[(e["pos"] >= 0) & ~e["qualifying"]]
    begins = look.drop_duplicates("tourney_id").set_index("tourney_id")["tourney_date"]
    options = {name: begins[g.unique()] for name, g in
               main.assign(id=m["tourney_id"].to_numpy()[main["pos"]]).groupby("tournament")["id"]}
    draw = {t: set(g["winner_id"]) | set(g["loser_id"]) for t, g in m.groupby("tourney_id")}

    people = People(matches[matches["tourney_date"] >= matches["tourney_date"].max() - 30000])        # tres años
    static = m.drop_duplicates("tourney_id").set_index("tourney_id")
    rows = []
    for r in e[e["qualifying"] & (e["pos"] < 0)].itertuples():
        gap = (options.get(r.tournament, begins[:0]) - r.start.normalize()).abs()
        if gap.empty or gap.min() > pd.Timedelta(days=4):
            continue
        t = gap.idxmin()
        row = {c: static.at[t, c] for c in ("tourney_name", "surface", "tourney_level", "tourney_date", "best_of", "level_source")}
        row |= {"tourney_id": t, "match_num": 0, "score": "6-4 6-4", "round": "Q1" if r.round == "Qualification Round 1" else "Q2"}
        rows.append(row | people.sides(r, draw[t]))
    return pd.DataFrame(rows)


def check():
    """Criterio de K-01: partidos encontrados en nuestros datos y con precio antes de empezar. Sin tocar la reserva."""
    e = load_events()
    m = pd.read_csv(TABLES / "atp_matches_clean.csv", low_memory=False, parse_dates=["tourney_date"])
    m = m[(m["tourney_date"] >= e["start"].min() - pd.Timedelta(days=30)) & (m["level_source"] != "futures")].reset_index(drop=True)
    e["pos"] = match_events(e, m)
    hit = e["pos"] >= 0
    j = e[hit].join(m[["winner_name", "minutes"]], on="pos")
    won = [same_player(tokens(a), tokens(w)) - same_player(tokens(b), tokens(w)) > 0
           for a, b, w in zip(j["player_A"], j["player_B"], j["winner_name"])]
    late = (j["end"] - j["start"]).dt.total_seconds() / 60 < j["minutes"]
    q = quotes(e)
    done = {json.loads(line)["event"] for t in e["tour"].unique() for line in _lines(t)}
    print(f"Partidos de Kalshi jugados antes de la reserva: {len(e):,} | con precios descargados: {e['event_ticker'].isin(done).sum():,}")
    print(f"Encontrados en nuestros datos: {hit.mean():.1%} | mismo ganador: {np.mean(won == (j['target'] == 1)):.2%} | "
          f"inicio posterior al real: {late[j['minutes'].notna()].mean():.1%}")
    groups = [("Todos", q), *q.groupby("tour"), *((("previas" if k else "cuadro final"), d) for k, d in q.groupby("qualifying"))]
    for name, g in groups:
        ok = g["bid"].notna()
        print(f"  {name:14s} {len(g):6,d} partidos | con compra y venta antes de empezar {ok.mean():6.1%} | diferencial "
              f"mediano {(g['ask'] - g['bid']).median():.0f} ¢ | último precio, minutos antes: mediana "
              f"{g['minutes'].median():.0f}, p95 {g['minutes'].quantile(.95):.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-reserve", action="store_true", help="solo partidos anteriores a la reserva final")
    ap.add_argument("--check", action="store_true", help="comprobar lo descargado, sin descargar nada")
    ap.add_argument("--seconds", type=float, help="parar después de este tiempo")
    args = ap.parse_args()
    if args.check:
        check()
        return
    update(args.seconds, not args.no_reserve)


if __name__ == "__main__":
    main()
