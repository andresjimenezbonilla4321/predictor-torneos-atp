"""
Continúa los datos de Jeff Sackmann (parados en junio de 2026) con TennisMyLife, que se actualiza a diario.

  - Descarga los ficheros en data/raw/tennismylife/. Son de uso personal, educativo o de investigación y no se
    pueden redistribuir, así que esa carpeta no se sube a GitHub.
  - Traduce sus identificadores de jugador a los de Sackmann: primero por los partidos que comparten las dos
    fuentes, después por el rival y, si no hay, por nombre y fecha de nacimiento. A los nuevos les asigna uno
    propio y estable.
  - Convierte los partidos al formato de atp_matches.csv, con la fecha de inicio del torneo.

No trae las previas de los Challenger. Lo usa data_set.py.
Comprobar el emparejamiento:  python -m predictor.data.tennismylife
"""
import re
import time
import unicodedata
import urllib.request

import numpy as np
import pandas as pd

from predictor.common import ROOT, close_reserve

URL = "https://stats.tennismylife.org/data/"
DIR = ROOT / "data" / "raw" / "tennismylife"
FILES = {"main": "{}.csv", "challenger": "{}_challenger.csv", "qualifying": "atp_quali/{}_atp_quali.csv"}
MAX_AGE_HOURS = 20            # los ficheros de los dos últimos años se vuelven a descargar si son más antiguos
NEW_ID = 10_000_000           # los identificadores de jugadores nuevos empiezan aquí
MAX_BIRTH_GAP = 30            # días de diferencia admitidos entre fechas de nacimiento
MIN_SHARE = 0.8               # sin fecha de nacimiento, parte de los partidos comunes que debe señalar al mismo jugador


# ------------------------------- descarga y lectura -------------------------------
def download(first_year, last_year, files=FILES):
    """Descarga lo que falte y refresca los dos últimos años: en enero aún pueden faltar partidos de diciembre. Devuelve los
    ficheros que no se han podido bajar."""
    failed = []
    for year in range(first_year, last_year + 1):
        for pattern in files.values():
            path = DIR / pattern.format(year)
            old = not path.exists() or (year >= last_year - 1 and time.time() - path.stat().st_mtime > MAX_AGE_HOURS * 3600)
            if not old:
                continue
            try:
                req = urllib.request.Request(URL + pattern.format(year), headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    body = resp.read().removeprefix(b"\xef\xbb\xbf")          # a veces empieza con una marca de codificación
                if not body.startswith(b"tourney_id"):
                    raise ValueError("no es el CSV esperado")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body)
            except Exception as e:                    # se sigue con la copia anterior, si la hay
                failed.append((pattern.format(year), type(e).__name__))
    return failed


def tourney_key(x):
    """'2026-0339' y '2026-339' son el mismo torneo."""
    year, _, number = str(x).partition("-")
    return f"{year}-{number.lstrip('0')}"


def load(first_year, last_year, files=FILES):
    parts = []
    for year in range(first_year, last_year + 1):
        for kind, pattern in files.items():
            path = DIR / pattern.format(year)
            if path.exists():
                parts.append(pd.read_csv(path, low_memory=False).assign(kind=kind))
    if not parts:
        raise FileNotFoundError(f"No hay datos de TennisMyLife en {DIR}")
    t = pd.concat(parts, ignore_index=True).dropna(subset=["winner_id", "loser_id"])
    t = t[(t["kind"] == "qualifying") == t["round"].isin(["Q1", "Q2", "Q3"])]
    t["winner_id"], t["loser_id"] = t["winner_id"].astype(str), t["loser_id"].astype(str)
    t["match_date"] = pd.to_datetime(t["tourney_date"].astype(str).str[:8], format="%Y%m%d")      # día del partido
    t["key"] = t["tourney_id"].map(tourney_key)
    # inicio del cuadro final, como en Sackmann; si solo hay previas, su primer día
    main_draw = t["match_date"].where(t["kind"] != "qualifying").groupby(t["key"]).transform("min")
    t["start"] = main_draw.fillna(t.groupby("key")["match_date"].transform("min"))
    return t.reset_index(drop=True)


# ------------------------------- jugadores -------------------------------
def norm(name):
    text = unicodedata.normalize("NFKD", str(name)).lower()
    return "".join(c for c in text if c.isalpha())


def clean_score(score):
    return " ".join(re.sub(r"\(\d+\)", "", str(score)).split()).upper()


def new_id(tml_id):
    """Identificador numérico y estable para quien no está en Sackmann."""
    return NEW_ID + int(tml_id, 36) if len(tml_id) <= 5 else NEW_ID * 100 + int(tml_id, 36) % (NEW_ID * 100)


def count_votes(pairs):
    """Por jugador de TennisMyLife, los candidatos de Sackmann ordenados por número de partidos que los señalan."""
    v = pairs.groupby(["tml", "pid"]).size().rename("votes").reset_index().sort_values("votes", ascending=False)
    v["share"] = v["votes"] / v.groupby("tml")["votes"].transform("sum")
    return {k: g for k, g in v.groupby("tml")}


def map_players(t, base, players):
    """Tabla por jugador de TennisMyLife: player_id (el de Sackmann o uno nuevo) y cómo se ha encontrado."""
    side = lambda s: t[[f"{s}_id", f"{s}_name", f"{s}_age", "match_date"]].set_axis(["tml", "name", "age", "date"], axis=1)
    who = pd.concat([side("winner"), side("loser")])
    who["dob"] = who["date"] - pd.to_timedelta(who["age"] * 365.25, unit="D")
    who = who.sort_values("date").groupby("tml").agg(name=("name", "last"), dob=("dob", "median"), n=("name", "size"))

    dob = pd.to_datetime(players["dob"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    born = dict(zip(players["player_id"], dob))
    full = (players["name_first"].fillna("") + " " + players["name_last"].fillna("")).map(norm)
    by_name = players["player_id"].groupby(full).apply(list).to_dict()

    # votos: el mismo torneo, ronda y marcador en las dos fuentes señalan al mismo ganador y al mismo perdedor
    on = ["key", "round", "sc"]
    a = t.assign(sc=t["score"].map(clean_score))[on + ["winner_id", "loser_id"]]
    b = base.assign(sc=base["score"].map(clean_score), key=base["tourney_id"].map(tourney_key))[on + ["winner_id", "loser_id"]]
    j = a[~a.duplicated(on, keep=False)].merge(b[~b.duplicated(on, keep=False)], on=on, suffixes=("_t", "_s"))
    votes = count_votes(pd.concat([j[[f"{s}_id_t", f"{s}_id_s"]].set_axis(["tml", "pid"], axis=1) for s in ("winner", "loser")]))

    def gap(pid, day):
        known = born.get(pid)
        return np.nan if pd.isna(day) or known is None or pd.isna(known) else abs((known - day).days)

    def elect(candidates, p, min_votes):
        """El más votado cuyo nacimiento o nombre también encaja; sin fecha, se piden varios votos."""
        for v in candidates.itertuples() if candidates is not None else ():
            far = gap(v.pid, p["dob"])
            same = norm(p["name"]) == name_of.get(v.pid)
            if far <= MAX_BIRTH_GAP or (v.share >= MIN_SHARE and (same or (np.isnan(far) and v.votes >= min_votes))):
                return v.pid
        return None

    name_of = dict(zip(players["player_id"], full))
    found = {tml: elect(votes.get(tml), p, 2) for tml, p in who.iterrows()}
    # segunda vuelta: quien jugó esa ronda contra un rival ya identificado
    a, b = (pd.concat([d[["key", "round", x, y]].set_axis(["key", "round", "me", "rival"], axis=1)
                       for x, y in (("winner_id", "loser_id"), ("loser_id", "winner_id"))]) for d in (a, b))
    a = a[a["me"].map(found).isna()]
    j = a.assign(rival=a["rival"].map(found)).dropna(subset=["rival"]).merge(b, on=["key", "round", "rival"], suffixes=("_t", "_s"))
    by_rival = count_votes(j[["me_t", "me_s"]].set_axis(["tml", "pid"], axis=1))

    out = []
    for tml, p in who.iterrows():
        pid, how = found[tml], "partidos"
        if pid is None:
            pid, how = elect(by_rival.get(tml), p, 3), "rival"
        if pid is None:
            same = by_name.get(norm(p["name"]), [])
            close = [i for i in same if gap(i, p["dob"]) <= MAX_BIRTH_GAP]
            unknown = [i for i in same if np.isnan(gap(i, p["dob"]))]
            if len(close) == 1:
                pid, how = close[0], "nombre y nacimiento"
            elif not close and len(same) == 1 and unknown:
                pid, how = same[0], "nombre"
        if pid is None:
            pid, how = new_id(tml), "nuevo"
        out.append((tml, p["name"], p["n"], int(pid), how))
    return pd.DataFrame(out, columns=["tml", "name", "n", "player_id", "how"]).set_index("tml")


# ------------------------------- conversión -------------------------------
def convert(t, base, players, ids):
    """Partidos de TennisMyLife con las columnas de atp_matches.csv."""
    out = t.copy()
    out["tourney_id"] = t["key"]
    out["tourney_date"] = t["start"].dt.strftime("%Y%m%d").astype(int)
    out["tourney_level"] = t["tourney_level"].replace({"250": "A", "500": "A", 250: "A", 500: "A"})
    out["tourney_name"] = np.where(t["kind"] == "challenger", t["tourney_name"].astype(str) + " CH", t["tourney_name"])
    out["level_source"] = np.where(t["kind"] == "main", "main", "challenger_qual")
    out["source_year"] = t["start"].dt.year

    # Altura, mano y país: los que ya constaban de cada jugador. Tomarlos de la fuente nueva solo cuando los
    # rellenó a posteriori daría pistas sobre quién acabó teniendo éxito.
    known = pd.concat([base[[f"{s}_id", f"{s}_ht", f"{s}_hand", f"{s}_ioc"]].set_axis(["id", "ht", "hand", "ioc"], axis=1)
                       for s in ("winner", "loser")]).groupby("id").last()
    names = dict(zip(players["player_id"], (players["name_first"].fillna("") + " " + players["name_last"].fillna("")).str.strip()))
    for s in ("winner", "loser"):
        pid = t[f"{s}_id"].map(ids["player_id"])
        out[f"{s}_id"] = pid
        out[f"{s}_name"] = pid.map(names).fillna(t[f"{s}_name"])
        for c in ("ht", "hand", "ioc"):
            out[f"{s}_{c}"] = np.where(pid.isin(known.index), pid.map(known[c]), t[f"{s}_{c}"])
    return out


def extend(base, players, since=None):
    """
    Añade a los datos de Sackmann los torneos que empiezan después de su último torneo. Con since se
    sustituyen todos los torneos desde esa fecha (sirve para medir cuánto se pierde al cambiar de fuente).
    """
    start = pd.to_datetime(base["tourney_date"].astype(str), format="%Y%m%d")
    first, last = int(start.max().year) - 4, max(int(p.stem) for p in DIR.glob("[0-9][0-9][0-9][0-9].csv"))
    t = load(first, last)
    ids = map_players(t, base, players)
    if since is None:
        new = t[(t["start"] > start.max()) & ~t["key"].isin(set(base["tourney_id"].map(tourney_key)))]
    else:
        base = base[start < pd.Timestamp(since)]
        new = t[(t["start"] >= pd.Timestamp(since)) & ~t["key"].isin(set(base["tourney_id"].map(tourney_key)))]
    rows = convert(new, base, players, ids)
    return pd.concat([base, rows[[c for c in base.columns if c in rows]]], ignore_index=True), ids


def rankings_from_matches(rankings, matches):
    """
    TennisMyLife no publica el ranking semanal, pero sí el de cada jugador en cada partido. Se añade una semana
    con el último valor conocido de cada uno, para que las predicciones no usen un ranking antiguo. Si dos coinciden en
    un puesto, es de quien lo tenía más tarde, y el otro (quizá lleva meses sin jugar) baja al siguiente.
    """
    last = rankings["ranking_date"].max()
    recent = matches[matches["tourney_date"] > last]
    if recent.empty:
        return rankings
    seen = pd.concat([recent[["tourney_date", f"{s}_id", f"{s}_rank", f"{s}_rank_points"]]
                      .set_axis(["date", "player", "rank", "points"], axis=1) for s in ("winner", "loser")])
    seen = seen.dropna(subset=["rank"]).sort_values("date").drop_duplicates("player", keep="last")
    old = rankings[(rankings["ranking_date"] == last) & ~rankings["player"].isin(seen["player"])]
    week = pd.concat([seen, old.assign(date=last)]).sort_values(["rank", "date"], ascending=[True, False], kind="stable")
    week = week.assign(rank=range(1, len(week) + 1), ranking_date=recent["tourney_date"].max())
    return pd.concat([rankings, week[rankings.columns]], ignore_index=True)


def check(base, players, first="2024-01-01"):
    """Emparejamiento y ganadores en los partidos que están en las dos fuentes, sin tocar la reserva final."""
    s = base[base["tourney_level"] != "D"]
    s = s.assign(start=pd.to_datetime(s["tourney_date"].astype(str), format="%Y%m%d"), key=s["tourney_id"].map(tourney_key))
    s = close_reserve(s[(s["start"] >= first)], "start")
    t = close_reserve(load(int(first[:4]) - 4, s["start"].dt.year.max()), "match_date")
    ids = map_players(t, base, players)
    t = t.assign(w=t["winner_id"].map(ids["player_id"]), l=t["loser_id"].map(ids["player_id"]))
    t["pair"], s["pair"] = ([tuple(sorted(x)) for x in zip(d[a], d[b])] for d, a, b in ((t, "w", "l"), (s, "winner_id", "loser_id")))
    seen = set(ids["player_id"])
    # Sackmann repite a algunas personas con dos identificadores: también valen si coinciden nombre y nacimiento
    who_is = {i: (norm(f"{f} {l}"), str(d)) for i, f, l, d in
              zip(players["player_id"], players["name_first"], players["name_last"], players["dob"])}
    people = {who_is[i] for i in seen if i in who_is}
    matched = lambda ids_: np.mean([i in seen or who_is.get(i) in people for i in ids_])
    q = s["round"].isin(["Q1", "Q2", "Q3"])
    j = s.merge(t[["key", "round", "pair", "w"]].drop_duplicates(["key", "round", "pair"]), on=["key", "round", "pair"], how="left")
    print(f"Desde {first} hasta la reserva final")
    for name, mk in (("Circuito principal", (s["level_source"] == "main")), ("Challenger", (s["level_source"] != "main") & ~q),
                     ("Previas ATP", q & (s["tourney_level"] != "C")), ("Previas Challenger", q & (s["tourney_level"] == "C"))):
        g, m = s[mk], j[mk.to_numpy()]
        who = pd.unique(pd.concat([g["winner_id"], g["loser_id"]]))
        both = pd.unique(pd.concat([g["winner_id"], g["loser_id"]])[pd.concat([g["key"], g["key"]]).isin(set(t["key"])).to_numpy()])
        found = m[m["w"].notna()]
        print(f"  {name:20s} {len(g):6,d} partidos | jugadores emparejados {matched(both):7.2%} (de todos, {matched(who):.2%}) | "
              f"partidos encontrados {len(found) / len(g):7.2%} | mismo ganador {(found['w'] == found['winner_id']).mean():7.2%}")
    now = t[t["match_date"] >= first]
    act = ids.loc[pd.unique(pd.concat([now["winner_id"], now["loser_id"]]))]
    print(f"  Jugadores de TennisMyLife en el periodo: {len(act):,} | {act['how'].value_counts().to_dict()}")
    print(f"  Dos jugadores con el mismo identificador: {act['player_id'].duplicated().sum()}")
    return ids


if __name__ == "__main__":
    from predictor.data.data_set import load_base
    check(*load_base()[:2])
