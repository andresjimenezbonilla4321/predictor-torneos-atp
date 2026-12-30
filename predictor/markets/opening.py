"""
Cuotas de apertura y de cierre de cuatro casas, 2014-2026, unidas a nuestros partidos: ATP y Challenger (tarea R-01 de docs/registro.md) y,
si están preparados (wta.py), los femeninos (S-02 y T-05).

  python -m predictor.markets.opening             # descarga lo que falte (55 MB), une los partidos y lo comprueba (≈ 1 min)

Fuente : Kaggle, «Tennis Results and Betting Odds», sacado de TennisExplorer. Sin licencia clara: solo para investigar, sin
         redistribuirlo. Los partidos de la reserva final se quitan al leer.
Salida : odds/opening/matched.csv.gz y matched_wta.csv.gz, una fila por partido, con la cuota del ganador (w) y del perdedor (l)

Cuidado: no dice a qué hora se publicó cada cuota de apertura, y cada casa abre a una distinta. En hándicap y total, la línea
es la del cierre, también para la cuota de apertura. La apertura de Betfair no sirve: es de cuando aún no había nadie.
"""
import urllib.request
import zipfile

import pandas as pd

from predictor.common import ROOT, TABLES, WTA_SERVE, close_reserve
from predictor.markets.kalshi import ROUNDS, match_events

URL = "https://www.kaggle.com/api/v1/datasets/download/alimoh89/tennis-results-and-betting-odds-20142025"
DIR = ROOT / "odds" / "opening"
ZIP, MATCHED, MATCHED_WTA = DIR / "tennis.zip", DIR / "matched.csv.gz", DIR / "matched_wta.csv.gz"
INSIDE = "tennis_matches_2014_2026/tennis_matches_2014_2026.csv"
HOUSES = {"b365": "bet365", "lad": "Ladbrokes", "uni": "Unibet", "bf": "Betfair"}
STAGES = {"open": "_opening", "close": ""}
ROUND_NAMES = {"round of 16": "R16", "quarterfinal": "QF", "semifinal": "SF", "final": "F"}
MAX_MARGIN = 0.25         # por encima, la cuota no es de verdad
KEY = ["tourney_id", "round", "winner_id", "loser_id"]


def download():
    if not ZIP.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        part = ZIP.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.rename(ZIP)


def valid_pair(a, b):
    """Las dos cuotas, o vacías si falta una o el margen es imposible."""
    a, b = (pd.to_numeric(x, errors="coerce") for x in (a, b))
    margin = 1 / a + 1 / b - 1
    ok = (a > 1) & (b > 1) & margin.between(-0.02, MAX_MARGIN)
    return a.where(ok), b.where(ok)


def tidy(raw, tour="ATP"):
    """
    Partidos de un circuito (ATP, con los Challenger, o WTA, con los ITF) con la fecha buena y las cuotas en columnas
    casa_mercado_momento_lado. El jugador a es el ganador.
    """
    day, text = pd.to_datetime(raw["match_date_formatted"], errors="coerce"), raw["match_date"].astype(str)
    # la otra columna de fecha pone el día antes que el mes: solo valen las filas en las que coinciden
    ok = (day.dt.strftime("%d.%m.%Y").str.replace(".", "", regex=False) == text.str[:2] + text.str[3:5] + text.str[6:10])
    d = close_reserve(raw.assign(start=day)[ok & (raw["tour"] == tour)], "start").reset_index(drop=True)
    out = d[["start", "tournament", "player_a", "player_b", "completed"]].copy()
    out["round"] = d["round"].map(ROUND_NAMES).map({v: k for k, v in ROUNDS.items()})
    new = {}
    for short, house in HOUSES.items():
        for stage, end in STAGES.items():
            if (short, stage) != ("bf", "open"):
                a, b = valid_pair(d[f"{house}_odds_a{end}"], d[f"{house}_odds_b{end}"])
                new[f"{short}_win_{stage}_w"], new[f"{short}_win_{stage}_l"] = a, b
            if short != "bf":
                a, b = valid_pair(d[f"{house}_odds_handicap_a{end}"], d[f"{house}_odds_handicap_b{end}"])
                new[f"{short}_hcp_{stage}_w"], new[f"{short}_hcp_{stage}_l"] = a, b
                a, b = valid_pair(d[f"{house}_odds_over{end}"], d[f"{house}_odds_under{end}"])
                new[f"{short}_tot_{stage}_over"], new[f"{short}_tot_{stage}_under"] = a, b
        if short != "bf":
            new[f"{short}_hcp_line"] = pd.to_numeric(d[f"{house}_handicap"], errors="coerce")
            new[f"{short}_tot_line"] = pd.to_numeric(d[f"{house}_total_games_line"], errors="coerce")
    new["games_w"], new["games_l"] = (pd.to_numeric(d[f"total_games_{s}"], errors="coerce") for s in "ab")
    return pd.concat([out, pd.DataFrame(new)], axis=1)


def link(odds, matches):
    """Une cada fila con nuestro partido. same_winner dice si las dos fuentes dan el mismo ganador."""
    from predictor.markets.kalshi import same_player, tokens
    parts = []
    for year, o in odds.groupby(odds["start"].dt.year):
        near = matches[matches["tourney_date"].between(f"{year - 1}-12-10", f"{year}-12-31")].reset_index(drop=True)
        events = o.rename(columns={"player_a": "player_A", "player_b": "player_B"}).assign(qualifying=False)
        row = match_events(events, near).to_numpy()
        o = o[row >= 0]
        found = near.iloc[row[row >= 0]].reset_index(drop=True)
        parts.append(pd.concat([found[KEY + ["tourney_date", "winner_name", "loser_name", "is_qualifying"]],
                                o.drop(columns="round").reset_index(drop=True)], axis=1))
    d = pd.concat(parts, ignore_index=True)
    d = d[d.pop("is_qualifying") == 0].drop_duplicates(KEY, keep="last")
    a, w, lo = ([tokens(x) for x in d[c]] for c in ("player_a", "winner_name", "loser_name"))
    return d.assign(same_winner=[same_player(x, y) >= same_player(x, z) for x, y, z in zip(a, w, lo)]).reset_index(drop=True)


def load(path=MATCHED):
    """Los partidos unidos en los que las dos fuentes dan el mismo ganador, sin la reserva final."""
    d = pd.read_csv(path, parse_dates=["start", "tourney_date"], low_memory=False)
    return close_reserve(close_reserve(d[d["same_winner"]], "start"), "tourney_date").reset_index(drop=True)


def build(raw, tour, folder, path):
    """Une las cuotas de un circuito con los partidos de `folder`, las guarda en `path` y enseña cuántas ha encontrado."""
    odds = tidy(raw, tour)
    m = pd.read_csv(folder / "atp_matches_clean.csv", low_memory=False, parse_dates=["tourney_date"],
                    usecols=KEY + ["tourney_date", "winner_name", "loser_name", "is_qualifying", "level_source"])
    m = close_reserve(m[(m["level_source"] != "futures") & (m["tourney_date"] >= "2013-12-10")], "tourney_date")
    d = link(odds, m)
    d.to_csv(path, index=False)

    ours = m[(m["is_qualifying"] == 0) & (m["tourney_date"] >= "2015")].merge(d[KEY + ["same_winner"]], on=KEY, how="left")
    print(f"\n{tour} | filas con cuotas: {len(odds):,} | unidas: {len(d):,} | mismo ganador: {d['same_winner'].mean():.2%}")
    print("Parte de nuestros partidos con cuota, por año:")
    print(ours["same_winner"].notna().groupby([ours["tourney_date"].dt.year, ours["level_source"]]).mean().unstack().round(3).to_string())
    has = d[[c for c in d if c.endswith("_w") and "_win_" in c]].notna().mean()
    print("Con cuota de cada casa:", {k: round(v, 2) for k, v in has.items()}, flush=True)


def main():
    download()
    with zipfile.ZipFile(ZIP) as z, z.open(INSIDE) as f:
        raw = pd.read_csv(f, low_memory=False)
    build(raw, "ATP", TABLES, MATCHED)
    if WTA_SERVE.exists():
        build(raw, "WTA", WTA_SERVE.parent, MATCHED_WTA)


if __name__ == "__main__":
    main()
