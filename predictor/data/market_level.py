"""
Cómo ve la casa a cada jugador: cuánto más fuerte o más débil que su Elo, según el último precio de sus partidos ANTERIORES (R-07).

El Elo solo aprende de quién gana. La casa también sabe quién está lesionado, quién viene cansado o quién es mejor de lo que
dicen sus resultados. Del partido que se predice no se usa ningún precio: solo los de los que ya se jugaron.

Con el último precio de cada partido se mira cuántos puntos de Elo separan a los dos según la casa y cuántos según nuestro Elo.
La diferencia se reparte entre los dos jugadores, y los partidos recientes pesan más.

Precios: la media de bet365, Ladbrokes y Unibet (markets/opening.py), desde 2014, y, al poner los datos al día (live.py), el de
Kalshi 5 minutos antes de empezar. Quien no tiene partidos con precio se queda en 0, que es fiarse del Elo.

La llama add_features.py, que escribe market_w, market_l, market_n_w y market_n_l.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from predictor.common import RESERVE_START, WORK_DIR, round_blocks, save_state, without_same_day

MEMORY = 0.7              # lo que pesa cada partido respecto al siguiente (elegido, como PRIOR, con partidos hasta 2018)
PRIOR = 1.0               # partidos imaginarios en los que la casa coincide con el Elo: frena al que solo tiene uno
LIMIT = 500               # puntos de Elo como mucho en un partido
CLIP = (.02, .98)
ELO = 400 / np.log(10)    # puntos de Elo por unidad de logit
# ¿lo llama live.py? Con los partidos femeninos no: su red aprendió sin precios, así que tampoco los ve al predecir
LIVE = re.fullmatch(r"live(_nuevo)?", Path(WORK_DIR or "").name) is not None


def book_close():
    """Probabilidad del ganador al cerrar, media de las casas sin margen, una fila por partido. Vacío si no hay archivo de cuotas."""
    from predictor.markets.compare_odds import remove_margin
    from predictor.markets.opening import KEY, MATCHED, load
    if not MATCHED.exists():
        return pd.DataFrame(columns=[*KEY, "close"])
    o = load()
    p = [pd.Series(np.asarray(remove_margin(o[f"{h}_win_close_w"], o[f"{h}_win_close_l"])), index=o.index) for h in ("b365", "lad", "uni")]
    return o[KEY].assign(close=pd.concat(p, axis=1).mean(axis=1)).dropna().drop_duplicates(KEY)


def kalshi_close(m):
    """Lo mismo con el punto medio de Kalshi 5 minutos antes de empezar, para los partidos de m: una serie con su posición en m."""
    from predictor.markets import kalshi
    if not (kalshi.DIR / "markets.csv.gz").exists():
        return pd.Series(dtype=float)
    q = kalshi.quotes(kalshi.load_events(open_reserve=True), 5)
    mid = (q["bid"] + q["ask"]) / 200
    q = q.assign(close=np.where(q["target"] == 1, mid, 1 - mid), row=kalshi.match_events(q, m))
    return q[(q["row"] >= 0) & q["close"].notna()].drop_duplicates("row").set_index("row")["close"]


def closing(m, live=None):
    """Probabilidad que daba el mercado al ganador de cada partido de m justo antes de empezar; NaN si no se sabe."""
    from predictor.markets.opening import KEY
    p = m[KEY].merge(book_close(), on=KEY, how="left")["close"].to_numpy(dtype=float, copy=True)
    if LIVE if live is None else live:
        recent = m[(m["tourney_date"] >= pd.Timestamp(RESERVE_START) - pd.Timedelta(days=30)) & (m["level_source"] != "futures")]
        k = kalshi_close(recent.reset_index(drop=True))
        rows = np.flatnonzero(m.index.isin(recent.index))[k.index.to_numpy(dtype=int)]
        p[rows] = np.where(np.isnan(p[rows]), k.to_numpy(), p[rows])
    return p


def level(state, p):
    """Puntos de Elo que la casa le suma (o le quita) a un jugador, y en cuántos partidos se basa."""
    total, weight, n = state.get(p, (0.0, 0.0, 0))
    return total / (weight + PRIOR), n


def run_market(m):
    """Recorre los partidos en orden y devuelve (columnas pre-partido, estado final). m necesita el Elo y `close`."""
    W, L, n = m["winner_id"].to_numpy(), m["loser_id"].to_numpy(), len(m)
    p = m["close"].clip(*CLIP).to_numpy(dtype=float)
    general = (m["elo_w"] - m["elo_l"]).to_numpy(dtype=float)
    surface = (m["elo_surf_w"] - m["elo_surf_l"]).to_numpy(dtype=float)
    gap = np.clip(ELO * np.log(p / (1 - p)) - (general + np.where(np.isnan(surface), general, surface)) / 2, -LIMIT, LIMIT)
    out, state = {c: np.zeros(n) for c in ("market_w", "market_l", "market_n_w", "market_n_l")}, {}
    for block in round_blocks(m):
        for i in block:
            for side, player in (("w", W[i]), ("l", L[i])):
                out[f"market_{side}"][i], out[f"market_n_{side}"][i] = level(state, player)
        for i in block:
            if not np.isnan(gap[i]):
                a, b = level(state, W[i])[0], level(state, L[i])[0]
                for player, x in ((W[i], gap[i] + b), (L[i], a - gap[i])):
                    total, weight, seen = state.get(player, (0.0, 0.0, 0))
                    state[player] = (MEMORY * total + x, MEMORY * weight + 1, seen + 1)
    return out, state


def add(m):
    """Añade a m las columnas market_* y guarda el estado final. Los partidos femeninos no tienen precios: se quedan en 0."""
    out, final = without_same_day(m.assign(close=closing(m)), run_market)
    save_state("market", final)
    return m.assign(**out)
