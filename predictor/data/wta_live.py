"""
Continúa los partidos femeninos (parados en junio de 2026) hasta hoy, para poder predecir los que vienen (tarea S-19 de docs/registro.md).

  - Circuito WTA: TennisMyLife, como en el masculino (tennismylife.py). Usa los mismos identificadores de jugadora que Sackmann.
  - WTA 125, ITF y previas de la WTA: Valuebetennis (CC BY 4.0), tomado del proyecto Tennis History Data. Solo trae el día, la
    superficie y el marcador: la ronda se deduce del orden y no hay estadísticas de saque. Antes de octubre le faltan partidos.

Todo es historial: con estos partidos no se entrena ni se mide nada. Lo usa wta.py --live.
"""
import re
import time
import urllib.request

import numpy as np
import pandas as pd

from predictor.common import ROOT
from predictor.data import tennismylife

FILES = {"main": "{}_wta.csv"}
SMALL = "https://raw.githubusercontent.com/sumeetamin/tennis-history-data/main/data/curated/post_2000/matches/wta_{}.csv.gz"
DIR = ROOT / "data" / "raw" / "valuebetennis"
FIRST = 2026                                              # el primer año que hay que completar
LEVELS = {"1000": "PM", "500": "P", "250": "I", "A": "I"}      # los demás se llaman igual que en Sackmann
MINOR = ("Challenger", "ITF")                             # el resto de Valuebetennis son partidos del circuito WTA
LADDER = ("R128", "R64", "R32", "R16", "QF", "SF", "F")
QUALIFYING = ("Q1", "Q2", "Q3")
NEW_ID = 1_000_000_000                                    # los identificadores de jugadoras que no están en Sackmann empiezan aquí
SAME_MATCH = (-3, 18)                                     # días entre el inicio de un torneo y uno de sus partidos


# ------------------------------- descarga -------------------------------
def download(last_year):
    """Baja lo que falte o tenga más de un día. Devuelve lo que no se ha podido bajar."""
    failed = [name for name, _ in tennismylife.download(FIRST, last_year, FILES)]
    DIR.mkdir(parents=True, exist_ok=True)
    for year in range(FIRST, last_year + 1):
        path = DIR / f"wta_{year}.csv.gz"
        if path.exists() and time.time() - path.stat().st_mtime < tennismylife.MAX_AGE_HOURS * 3600:
            continue
        try:
            ask = urllib.request.Request(SMALL.format(year), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(ask, timeout=120) as answer:
                path.write_bytes(answer.read())
        except OSError:
            failed.append(path.name)
    return failed


# ------------------------------- TennisMyLife -------------------------------
def main_tour(last_year):
    """Partidos del cuadro final de la WTA, con las columnas de Sackmann."""
    t = tennismylife.load(FIRST, last_year, FILES)
    for s in ("winner", "loser"):
        t[f"{s}_id"] = pd.to_numeric(t[f"{s}_id"], errors="coerce")
    t = t.dropna(subset=["winner_id", "loser_id"]).astype({"winner_id": "int64", "loser_id": "int64"})
    level = t["tourney_level"].astype(str).str.replace(r"\.0$", "", regex=True)
    # altura, mano y país pudieron rellenarse después: no se copian
    out = t.drop(columns=[f"{s}_{c}" for s in ("winner", "loser") for c in ("ht", "hand", "ioc")])
    return out.assign(tourney_id=t["key"], tourney_level=level.replace(LEVELS), file="main", day=t["match_date"])


# ------------------------------- Valuebetennis -------------------------------
def player_id(text):
    """'sackmann:wta:219331' es el de siempre; 'valuebetennis:wta:117531', uno nuevo."""
    source, _, number = str(text).rpartition(":")
    return int(number) + (0 if source.startswith("sackmann") else NEW_ID)


def match_tiebreak(score):
    """Un tercer set '10-8' es un super tie-break, que en Sackmann va entre corchetes."""
    return re.sub(r"\b(\d{2,}-\d+|\d+-\d{2,})\b", r"[\1]", re.sub(r"\(\d+\)", "", str(score)))


def rounds(g, ladder):
    """La ronda de cada partido de un torneo según cuántos llevaba ya cada jugadora, contando desde el último hacia atrás."""
    played, step = {}, []
    for w, l in zip(g["winner_id"], g["loser_id"]):
        n = max(played.get(w, 0), played.get(l, 0))
        played[w] = played[l] = n + 1
        step.append(n)
    return [ladder[max(len(ladder) - 1 - (max(step) - n), 0)] for n in step]


def minor(v):
    """WTA 125, ITF y, de la WTA, lo que no está en TennisMyLife: las previas. Un torneo es un nombre y una semana de lunes a domingo."""
    v = v.assign(day=pd.to_datetime(v["event_date"]), winner_id=v["winner_id"].map(player_id), loser_id=v["loser_id"].map(player_id),
                 score=v["score"].map(match_tiebreak)).sort_values("day", kind="stable")
    v["start"] = v["day"] - pd.to_timedelta(v["day"].dt.dayofweek, unit="D")
    small = v["category"].isin(MINOR)
    v["tourney_level"] = np.where(small, v["tourney_name"].str.extract(r"^W(\d+)\b")[0].fillna("C"), "P")
    v["tourney_id"] = v["start"].dt.strftime("%Y%m%d-") + v["tourney_name"] + np.where(small, "", " (previa)")
    v["round"] = ""
    for (_, main), g in v.groupby(["tourney_id", ~small], sort=False):
        v.loc[g.index, "round"] = rounds(g, QUALIFYING if main else LADDER)
    return v.assign(file="qual_itf", best_of=3)


def unseen(new, known):
    """Filas de `new` que no están en `known`: la misma ganadora, la misma rival y casi las mismas fechas son el mismo partido."""
    pair = ["winner_id", "loser_id"]
    j = new[[*pair, "day"]].reset_index().merge(known[[*pair, "start"]], on=pair)
    gap = (j["day"] - j["start"]).dt.days
    return new[~new.index.isin(j.loc[gap.between(*SAME_MATCH), "index"])]


# ------------------------------- unión -------------------------------
def extend(base, last_year):
    """Añade a los partidos de Sackmann los que se han jugado después."""
    start = pd.to_datetime(base["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    known = base[["winner_id", "loser_id"]].assign(start=start)
    top = main_tour(last_year)
    top = unseen(top[top["start"] > start[base["file"] == "main"].max()].reset_index(drop=True), known)
    parts, files = [top], [DIR / f"wta_{y}.csv.gz" for y in range(FIRST, last_year + 1)]
    raw = [d[d["source"] == "valuebetennis"] for d in (pd.read_csv(p, low_memory=False) for p in files if p.exists())]
    if raw:
        v = minor(pd.concat(raw, ignore_index=True))
        parts.append(unseen(v, pd.concat([known, top[["winner_id", "loser_id", "start"]]])))
    new = pd.concat(parts, ignore_index=True)
    new["tourney_date"], new["source_year"] = new["start"].dt.strftime("%Y%m%d").astype(int), new["start"].dt.year
    return pd.concat([base, new[[c for c in base.columns if c in new]]], ignore_index=True)


def add_players(players, matches):
    """Las jugadoras nuevas, con el nombre que traen los partidos."""
    who = pd.concat([matches[[f"{s}_id", f"{s}_name"]].set_axis(["player_id", "name"], axis=1) for s in ("winner", "loser")])
    who = who[~who["player_id"].isin(players["player_id"])].drop_duplicates("player_id", keep="last")
    first = who["name"].astype(str).str.partition(" ")
    new = pd.DataFrame({"player_id": who["player_id"], "name_first": first[0], "name_last": first[2]})
    return pd.concat([players, new], ignore_index=True)
