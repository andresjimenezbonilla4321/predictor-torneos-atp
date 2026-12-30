"""
Prepara los partidos femeninos (WTA e ITF), con los que la red aprende además de los masculinos (tarea K-06 de docs/registro.md).

  python -m predictor.data.wta             # ≈ 1,5 min; la primera vez descarga los datos
  python -m predictor.data.wta --refresh   # vuelve a descargarlos

Sirven para entrenar las dos redes y para probar la estrategia en la WTA (S-02). Pasan por los mismos pasos que los masculinos
(limpieza, Elo, forma y saque), pero en su propia carpeta, así que ningún dato de un circuito llega al otro.

Fuente : datos de Jeff Sackmann (CC BY-NC-SA 4.0), del mismo espejo que data_set.py. Llegan hasta junio de 2026.
         Con --live se añaden los posteriores (wta_live.py): solo prepara las tablas de partida, y el resto lo hace live.py.
Salida : data/wta/atp_matches_serve.csv (mismo formato y nombres que los masculinos)
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from predictor.common import ROOT, TABLES, WTA_SERVE
from predictor.data import wta_live
from predictor.data.data_set import RAW, WARNING, YEARS
from predictor.data.tennismylife import rankings_from_matches

BASE = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/wta/"
DIR = WTA_SERVE.parent
STEPS = ("clean_matches", "compute_elo", "add_features", "add_serve_stats")

# categorías: el cuadro principal y las que equivalen a un Challenger; el resto de ITF solo es historial, como los Futures
TOP = {"G", "PM", "P", "I", "T1", "T2", "T3", "T4", "T5", "F", "O", "W", "CC", "D"}
SECOND = {"C", "100", "80", "75", "60", "50"}
ROUNDS = {"Q1", "Q2", "Q3", "RR", "ER", "R128", "R64", "R32", "R16", "QF", "SF", "BR", "F"}
SERVE = [f"{s}_{c}" for s in "wl" for c in ("ace", "df", "svpt", "1stIn", "1stWon", "2ndWon")]
TEXT = {"tourney_id", "tourney_name", "surface", "tourney_level", "score", "round", "file",
        *(f"{s}_{c}" for s in ("winner", "loser") for c in ("entry", "name", "hand", "ioc"))}


def download(refresh=False):
    path = RAW / "wta_matches.csv"
    if refresh or not path.exists():
        parts = []
        for year in YEARS:
            for name in ("wta_matches", "wta_matches_qual_itf"):
                d = pd.read_csv(f"{BASE}{name}_{year}.csv", low_memory=False)
                parts.append(d.assign(source_year=year, file="main" if name == "wta_matches" else "qual_itf"))
        RAW.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_csv(path, index=False)
    return pd.read_csv(path, low_memory=False)


def convert(m):
    """Al formato de atp_matches.csv: level_source según la categoría y sin estadísticas de saque incompletas o imposibles."""
    m = m[m["round"].isin(ROUNDS)].copy()
    level = m["tourney_level"].astype(str).str.replace(r"\.0$", "", regex=True)
    m["tourney_level"] = level
    m["level_source"] = np.where(level.isin(TOP) & (m["file"] == "main"), "main",
                                 np.where(level.isin(TOP | SECOND), "challenger_qual", "futures"))
    for c in m.columns.difference([*TEXT, "level_source"]):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    bad = m[SERVE].isna().any(axis=1)
    for s in "wl":
        bad |= ~m[f"{s}_svpt"].between(10, 300) | (m[f"{s}_1stWon"] + m[f"{s}_2ndWon"] > m[f"{s}_svpt"]) | (m[f"{s}_ace"] > m[f"{s}_svpt"])
    m.loc[bad, SERVE] = np.nan
    return m.drop(columns="file")


def live():
    """Partidos, jugadoras y ranking hasta hoy, en la carpeta de trabajo (PREDICTOR_WORK_DIR)."""
    last_year = pd.Timestamp.today().year
    failed = wta_live.download(last_year)
    m, base = wta_live.extend(download(), last_year), []
    for name, source in (("wta_players", "wta_players"), ("wta_rankings", "wta_rankings_current")):
        path = RAW / f"{name}.csv"
        if not path.exists():
            pd.read_csv(f"{BASE}{source}.csv", low_memory=False).to_csv(path, index=False)
        base.append(pd.read_csv(path, low_memory=False))
    TABLES.mkdir(parents=True, exist_ok=True)
    convert(m).to_csv(TABLES / "atp_matches.csv", index=False)
    wta_live.add_players(base[0], m).to_csv(TABLES / "atp_players.csv", index=False)
    rankings_from_matches(base[1], m).to_csv(TABLES / "atp_rankings.csv", index=False)
    if failed:
        print(f"{WARNING}no se ha podido bajar {', '.join(failed)}; se usa la copia anterior, si la hay")
    print(f"Partidos femeninos: {len(m):,} | último torneo: {int(m['tourney_date'].max())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="volver a descargar los datos")
    ap.add_argument("--live", action="store_true", help="añadir los partidos hasta hoy; lo usa live.py")
    args = ap.parse_args()
    if args.live:
        live()
        return
    m = convert(download(args.refresh))
    DIR.mkdir(parents=True, exist_ok=True)
    m.to_csv(DIR / "atp_matches.csv", index=False)
    print(f"Partidos femeninos: {len(m):,} | " + ", ".join(f"{k}: {v:,}" for k, v in m["level_source"].value_counts().items()), flush=True)
    env = os.environ | {"PREDICTOR_WORK_DIR": str(DIR)}
    for step in STEPS:
        with open(DIR / f"{step}.log", "w", encoding="utf-8") as log:
            order = [sys.executable, "-X", "utf8", "-m", f"predictor.data.{step}"]
            done = subprocess.run(order, cwd=ROOT, env=env, stdout=log, stderr=log)
        if done.returncode:
            sys.exit(f"Falló {step}.py con los partidos femeninos: mira {DIR / f'{step}.log'}")
        print(f"  {step}: hecho", flush=True)


if __name__ == "__main__":
    main()
