"""
Descarga partidos, jugadores y rankings ATP.

Fuentes:
  - Hasta junio de 2026, datos de Jeff Sackmann (licencia CC BY-NC-SA 4.0) desde el espejo
    'Aneeshers/tennis-sackmann-archive', que ya no cambia: se guarda en data/raw/sackmann/ y no se vuelve a bajar.
    Incluye los Futures (M15 y M25), que solo sirven de historial: no se predicen ni se evalúan (tarea M-06 de docs/registro.md).
  - Con --live, además, TennisMyLife (tennismylife.py) desde esa fecha, para predecir partidos actuales, y Kalshi
    (kalshi.py) para saber quién ganó las previas de Challenger y los Futures, que TennisMyLife no trae. No es la opción
    por defecto: de esos partidos falta el marcador y eso empeora algo las predicciones (tarea D-01 de docs/registro.md).

Salida: atp_matches.csv, atp_players.csv, atp_rankings.csv

Ejecutar:  python -m predictor.data.data_set [--live]       (--refresh vuelve a descargar también el espejo)
"""
import argparse
from datetime import date

import pandas as pd

from predictor.common import ROOT, TABLES
from predictor.data import tennismylife
from predictor.markets import kalshi

BASE = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/atp/"

START_YEAR = 2000
END_YEAR = 2026
RAW = ROOT / "data" / "raw" / "sackmann"
WARNING = "AVISO: "           # live.py busca estas líneas para enseñarlas

YEARS = range(START_YEAR, END_YEAR + 1)


def load_years(prefix, failed):
    dfs = []
    for y in YEARS:
        url = f"{BASE}{prefix}_{y}.csv"
        try:
            df = pd.read_csv(url, low_memory=False)
            df["source_year"] = y
            dfs.append(df)
        except Exception as e:
            failed.append((prefix, y, type(e).__name__))
    if not dfs:
        raise RuntimeError(f"No se pudo descargar nada para '{prefix}'. Ejemplo de URL: {BASE}{prefix}_{START_YEAR}.csv")
    return pd.concat(dfs, ignore_index=True)


def load_base(refresh=False):
    """Partidos, jugadores, rankings y Futures de Sackmann, de la copia local si existe."""
    files = [RAW / f"{n}.csv" for n in ("matches", "players", "rankings", "futures")]
    if not refresh and all(f.exists() for f in files):
        return tuple(pd.read_csv(f, low_memory=False) for f in files)
    failed = []

    # Partidos
    main_tour = load_years("atp_matches", failed)
    main_tour["level_source"] = "main"

    chall = load_years("atp_matches_qual_chall", failed)
    chall["level_source"] = "challenger_qual"

    matches = pd.concat([main_tour, chall], ignore_index=True)

    futures = load_years("atp_matches_futures", failed)
    futures["level_source"] = "futures"
    futures = futures[futures["round"] != "Q4"]

    # Jugadores
    players = pd.read_csv(BASE + "atp_players.csv", low_memory=False)

    # Rankings: solo desde START_YEAR
    rank_files = ["00s", "10s", "20s", "current"]
    rankings = pd.concat(
        [pd.read_csv(f"{BASE}atp_rankings_{r}.csv", low_memory=False) for r in rank_files],
        ignore_index=True,
    )
    rankings = rankings[rankings["ranking_date"] >= START_YEAR * 10000]
    rankings = rankings.drop_duplicates().reset_index(drop=True)

    # el año en curso puede no existir todavía: no es un error grave
    print("Descargas fallidas del espejo:", failed if failed else "ninguna")
    RAW.mkdir(parents=True, exist_ok=True)
    for d, f in zip((matches, players, rankings, futures), files):
        d.to_csv(f, index=False)
    return matches, players, rankings, futures


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="volver a descargar también el espejo de Sackmann")
    ap.add_argument("--live", action="store_true", help="añadir los partidos posteriores de TennisMyLife")
    args = ap.parse_args()

    matches, players, rankings, futures = load_base(args.refresh)
    if args.live:
        n, last = len(matches), pd.Timestamp(str(matches["tourney_date"].max()))
        failed = tennismylife.download(END_YEAR - 4, max(END_YEAR, date.today().year))
        matches, _ = tennismylife.extend(matches, players)
        rankings = tennismylife.rankings_from_matches(rankings, matches)
        print(f"Añadidos de TennisMyLife: {len(matches) - n:,} partidos")
        if failed:
            print(f"{WARNING}no se ha podido bajar {', '.join(name for name, _ in failed)}; se usa la copia anterior, si la hay")
        # las previas de Challenger y los Futures, que TennisMyLife no tiene, salen de Kalshi (solo quién ganó)
        try:
            kalshi.update_events()
        except (OSError, RuntimeError) as e:
            print(f"{WARNING}Kalshi no responde; se usa lo ya descargado ({e})")
        if (kalshi.DIR / "markets.csv.gz").exists():
            events = kalshi.load_events(("challenger",), open_reserve=True)
            extra = kalshi.qualifying_results(matches, events[events["start"] > last + pd.Timedelta(days=4)])
            matches = pd.concat([matches, extra.assign(source_year=extra["tourney_date"] // 10000)], ignore_index=True)
            print(f"Añadidas de Kalshi: {len(extra):,} previas de Challenger")
            extra = kalshi.futures_results(futures, matches, players, kalshi.load_events(("itf",), open_reserve=True))
            futures = pd.concat([futures, extra], ignore_index=True)
            print(f"Añadidos de Kalshi: {len(extra):,} partidos de Futures")

    matches = pd.concat([matches, futures], ignore_index=True)

    TABLES.mkdir(parents=True, exist_ok=True)
    matches.to_csv(TABLES / "atp_matches.csv", index=False)
    players.to_csv(TABLES / "atp_players.csv", index=False)
    rankings.to_csv(TABLES / "atp_rankings.csv", index=False)

    print("matches:", matches.shape, "| players:", players.shape, "| rankings:", rankings.shape)
    print(matches["level_source"].value_counts().to_string())
    print("Último torneo:", matches["tourney_date"].max())


if __name__ == "__main__":
    main()
